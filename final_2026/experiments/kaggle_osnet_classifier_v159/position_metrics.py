"""Post-forward GT centre errors, coverage and paired common-target analysis."""
from common_bounded import *
import pandas as pd,configparser

def error_fields(pred_xyxy,gt_xywh,w,h):
    p=np.asarray(pred_xyxy,float);g=np.asarray(gt_xywh,float)
    pc=(p[:2]+p[2:])/2;gc=g[:2]+g[2:]/2;delta=pc-gc;e=float(np.linalg.norm(delta))
    return dict(dx_px=float(delta[0]),dy_px=float(delta[1]),l2_px=e,l2_diag_pct=100*e/np.hypot(w,h),pred_x=float(pc[0]),pred_y=float(pc[1]),gt_x=float(gc[0]),gt_y=float(gc[1]))

def stats(rows):
    if not rows:return dict(n=0,mean_l2_px=None,rmse_l2_px=None,p50_l2_px=None,p95_l2_px=None,mean_abs_dx_px=None,mean_abs_dy_px=None,mean_l2_diag_pct=None,rmse_l2_diag_pct=None)
    e=np.asarray([r['l2_px'] for r in rows]);z=np.asarray([r['l2_diag_pct'] for r in rows])
    return dict(n=len(rows),mean_l2_px=float(e.mean()),rmse_l2_px=float(np.sqrt(np.mean(e**2))),p50_l2_px=float(np.median(e)),p95_l2_px=float(np.quantile(e,.95)),mean_abs_dx_px=float(np.mean([abs(r['dx_px']) for r in rows])),mean_abs_dy_px=float(np.mean([abs(r['dy_px']) for r in rows])),mean_l2_diag_pct=float(z.mean()),rmse_l2_diag_pct=float(np.sqrt(np.mean(z**2))))

def select_prior(rows):
    # One prior per GT person/target frame: shortest SOURCE gap, then raw ID.
    # NEVER choose by current GT error or by closeness to the target.
    chosen={}
    for r in rows:
        key=(r['scene'],r['frame'],r['gt_id'])
        if key not in chosen or (r['gap_frames'],r['raw_id'])<(chosen[key]['gap_frames'],chosen[key]['raw_id']):chosen[key]=r
    return chosen

def gap_label(gap):
    return '1_previous_frame' if gap==1 else '2_to_4' if gap<=4 else '5_to_15' if gap<=15 else '16_plus'

def evaluate_positions(out,ds,matches,methods,layout):
    out=Path(out);dst=out/'position';dst.mkdir(exist_ok=True);gt={};dims={};eligible=0;output={m:[] for m in methods};source={};output_lookup={}
    for scene,info in layout.items():
        cfg=configparser.ConfigParser();cfg.read(ASSETS/'data'/scene/'seqinfo.ini');w=int(cfg['Sequence']['imWidth']);h=int(cfg['Sequence']['imHeight']);dims[scene]=(w,h)
        first=None
        for method in methods:
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian')
            signature=exact_digest([data['original_gt_ids'],data['gt_dets']])
            if first is None:
                first=signature
                for f,(ids,boxes) in enumerate(zip(data['original_gt_ids'],data['gt_dets']),1):
                    for ident,box in zip(ids,boxes):gt[scene,f,int(ident)]=np.asarray(box,float).copy();eligible+=1
            else:assert signature==first,'Eligible GT population differs across methods.'
            # Preprocessed boxes retain xywh format; original IDs before relabel.
            for f,(ids,boxes) in enumerate(zip(data['original_tracker_ids'],data['tracker_dets']),1):
                for ident,box in zip(ids,boxes):output_lookup[method,scene,f,int(ident)]=np.asarray(box,float).copy()
    for r in matches:
        method=r['variant'];scene=r['sequence'];f=int(r['frame']);tid=int(r['track_id']);g=int(r['gt_id']);box=output_lookup[method,scene,f,tid]
        source[method,scene,f,tid]=g
        p=np.r_[box[:2],box[:2]+box[2:]];w,h=dims[scene]
        output[method].append(dict(method=method,scene=scene,frame=f,gt_id=g,track_id=tid,**error_fields(p,gt[scene,f,g],w,h)))
    summaries=[];audit=[];motion={m:[] for m in methods};chosen={}
    prior_path=out/'motion_priors.csv'
    priors=pd.read_csv(prior_path).to_dict('records') if prior_path.exists() else []
    for method in methods:
        rows=[r for r in priors if r['method']==method];counts=dict(total_prior_rows=len(rows),unconfirmed=0,no_source_id=0,no_source_GT_match=0,no_target_GT=0,qualified_rows=0,duplicates_removed=0)
        for r in rows:
            if not r['confirmed']:counts['unconfirmed']+=1;continue
            if pd.isna(r['source_output_id']):counts['no_source_id']+=1;continue
            scene=r['scene'];f=int(r['frame']);s=int(r['source_frame']);ident=int(r['source_output_id']);assert s<f and int(r['gap_frames'])==f-s
            g=source.get((method,scene,s,ident))
            if g is None:counts['no_source_GT_match']+=1;continue
            box=gt.get((scene,f,g))
            if box is None:counts['no_target_GT']+=1;continue
            w,h=dims[scene];entry=dict(r,frame=f,source_frame=s,gt_id=g,raw_id=int(r['raw_id']),gap_frames=f-s,**error_fields([r['l'],r['t'],r['r'],r['b']],box,w,h))
            motion[method].append(entry);counts['qualified_rows']+=1
        chosen[method]=select_prior(motion[method]);counts['duplicates_removed']=len(motion[method])-len(chosen[method]);counts['selected_rows']=len(chosen[method]);audit.append(dict(method=method,**counts))
        for scene in list(layout)+['COMBINED_SEQ']:
            o=output[method] if scene=='COMBINED_SEQ' else [r for r in output[method] if r['scene']==scene]
            z=list(chosen[method].values());z=z if scene=='COMBINED_SEQ' else [r for r in z if r['scene']==scene]
            den=eligible if scene=='COMBINED_SEQ' else sum(k[0]==scene for k in gt)
            for kind,sample in [('output_all_matched',o),('prior_qualified_selected',z)]:summaries.append(dict(method=method,scene=scene,kind=kind,eligible_GT=den,coverage_pct=100*len(sample)/den if den else None,**stats(sample)))
    paired=[];paired_rows=[]
    for method in methods:
        if method=='Official_ByteTrack':continue
        oa={(r['scene'],r['frame'],r['gt_id']):r for r in output['Official_ByteTrack']};ob={(r['scene'],r['frame'],r['gt_id']):r for r in output[method]}
        ma=chosen['Official_ByteTrack'];mb=chosen[method]
        sets=[('output_common_target',oa,ob,sorted(oa.keys()&ob.keys())),('prior_common_target',ma,mb,sorted(ma.keys()&mb.keys()))]
        strict=[k for k in ma.keys()&mb.keys() if ma[k]['source_frame']==mb[k]['source_frame']]
        sets.append(('prior_common_same_source',ma,mb,sorted(strict)))
        for kind,a,b,keys in sets:
            for scene in list(layout)+['COMBINED_SEQ']:
                kk=keys if scene=='COMBINED_SEQ' else [k for k in keys if k[0]==scene]
                aa=[a[k] for k in kk];bb=[b[k] for k in kk]
                for name,rs in [('Official_ByteTrack',aa),(method,bb)]:paired.append(dict(comparison=method,method=name,scene=scene,kind=kind,**stats(rs)))
            for k in keys:
                x=a[k];y=b[k];paired_rows.append(dict(comparison=method,kind=kind,scene=k[0],frame=k[1],gt_id=k[2],official_l2_px=x['l2_px'],combined_l2_px=y['l2_px'],delta_l2_px=y['l2_px']-x['l2_px'],official_l2_diag_pct=x['l2_diag_pct'],combined_l2_diag_pct=y['l2_diag_pct'],official_source_frame=x.get('source_frame'),combined_source_frame=y.get('source_frame'),official_gap=x.get('gap_frames'),combined_gap=y.get('gap_frames'),combined_mode=y.get('mode'),gt_x=x['gt_x'],gt_y=x['gt_y'],official_x=x['pred_x'],official_y=x['pred_y'],combined_x=y['pred_x'],combined_y=y['pred_y']))
    gap_rows=[]
    for method in methods:
        for gap in ['1_previous_frame','2_to_4','5_to_15','16_plus']:
            for mode in ['all','own_kalman','kalman_plus_current_visual_motion','official_kalman']:
                z=[r for r in chosen[method].values() if gap_label(r['gap_frames'])==gap and (mode=='all' or r['mode']==mode)]
                if z:gap_rows.append(dict(method=method,gap=gap,mode=mode,**stats(z)))
    paired_gaps=[]
    for method in methods:
        if method=='Official_ByteTrack':continue
        for gap in ['1_previous_frame','2_to_4','5_to_15','16_plus']:
            for mode in ['all','own_kalman','kalman_plus_current_visual_motion']:
                rr=[r for r in paired_rows if r['comparison']==method and r['kind']=='prior_common_same_source' and gap_label(r['combined_gap'])==gap and (mode=='all' or r['combined_mode']==mode)]
                if rr:
                    for label,key in [('Official_ByteTrack','official'),(method,'combined')]:
                        errors=[dict(l2_px=r[key+'_l2_px'],l2_diag_pct=r[key+'_l2_diag_pct'],dx_px=r[key+'_x']-r['gt_x'],dy_px=r[key+'_y']-r['gt_y']) for r in rr]
                        paired_gaps.append(dict(comparison=method,method=label,gap=gap,combined_mode=mode,**stats(errors)))
    base.write(dst/'position_summary.csv',summaries);base.write(dst/'position_paired.csv',paired);base.write(dst/'position_paired_rows.csv',paired_rows);base.write(dst/'prior_exclusions.csv',audit);base.write(dst/'prior_gap_mode.csv',gap_rows);base.write(dst/'prior_paired_gap_mode.csv',paired_gaps)
    base.write(dst/'output_error_rows.csv',[r for rows in output.values() for r in rows]);base.write(dst/'prior_error_rows.csv',[r for rows in chosen.values() for r in rows.values()])
    base.save(dst/'DEFINITION.json',dict(GT_only_after_forward_lock=True,box_format='GT/output xywh converted to center;logged priors xyxy',error='Euclidean center displacement;RMSE=sqrt(mean(L2 squared));image-diagonal percent per image',output='Native CLEAR accepted matches at IoU.5;report all-match coverage and paired intersection by GT/frame',prior='Confirmed pre-association rows whose source observation output matches GT under native CLEAR,and same GT is eligible at target. Does not require a target detection/current match. Combined uses current image P3 for visual correction:NOT blind forecasting.',duplicate_rule='Shortest source observation gap,then lowest raw ID;never target distance',strict_pair='Same GT/frame AND same source observation frame after prior selection',gap='Observation gap,not proven GT occlusion duration',eligible_GT_observations=eligible))
    print('POSITION COMPLETE:',len(paired_rows),'paired observation rows; audit denominators/exclusions exported.',flush=True)
