"""Actual cached-image detections, strict offline labels; no GT-conditioned forward."""
import assoc_config as q
import infer_res as io
from box_metrics import iou
import torch,numpy as np,json
def owner(box,frame,gt):
    rows=gt[gt[:,0]==frame];b=rows[:,2:6].copy();b[:,2:]+=b[:,:2];ov=iou([box],b)[0];valid=(rows[:,6]!=0)&(rows[:,7]==1)&(rows[:,4]>0)&(rows[:,5]>0)
    hits=np.flatnonzero((ov>=.5)&valid)
    if ((ov>=.5)&~valid).any() or len(hits)!=1:return None,None
    return int(rows[hits[0],1]),float(ov[hits[0]])
def main():
    q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);io.cv2.setNumThreads(1);scaler=json.loads((q.source.BASE.prior.source.OUT/'scaler.json').read_text());m=q.source.JointModel(scaler['mean'],scaler['std']).eval().requires_grad_(False)
    split=json.loads(q.source.BASE.SPLIT.read_text());gts={};records=[];groups=[];audit=[]
    for record in q.source.D.inventory()['records']:
        r=dict(record);part=r['partition'];assert q.digest(q.source.BASE.prior.source.OUT/r['path'])==r['sha256'];scene=r['scene'];info=split[scene];w,h=info['width'],info['height'];scale=min(320/w,320/h);rw,rh=round(w*scale),round(h*scale);tr=dict(width=w,height=h,sx=rw/w,sy=rh/h,left=(320-rw)//2,top=(320-rh)//2)
        b=q.source.D.load(r['path'])
        with torch.no_grad():
            raw=m.detector(b['img']);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred[1:2],tr,.1)
        # GT is loaded only after the GT-free detector forward for this pair.
        if scene not in gts:gts[scene]=np.loadtxt(q.source.reference.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        gt=gts[scene]
        with np.load(q.source.BASE.prior.source.OUT/r['path']) as z:ids=z['label_GT_ids'].copy()
        labels=[owner(box[:4],r['current_frame'],gt) for box in boxes];norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/320;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/320
        previous=b['previous_boxes'].numpy();kf=b['kf_boxes'].numpy();counts=dict(source_unknown=0,unknown_candidates=0,no_positive=0,no_competition=0,retained=0)
        for row,gid in enumerate(ids):
            src=previous[row].copy();src[[0,2]]=(src[[0,2]]*320-tr['left'])/tr['sx'];src[[1,3]]=(src[[1,3]]*320-tr['top'])/tr['sy'];srcowner,_=owner(src,r['source_frame'],gt)
            if srcowner is None or srcowner!=int(gid):counts['source_unknown']+=1;continue
            wh=previous[row,2:]-previous[row,:2];kc=(kf[row,:2]+kf[row,2:])/2;kw=wh if r['gap']>1 else kf[row,2:]-kf[row,:2];predbox=np.r_[kc-kw/2,kc+kw/2];overlap=iou([predbox],norm)[0];dist=np.square(((norm[:,:2]+norm[:,2:])/2-kc)/wh).sum(1)
            for stage,mask in [('high',boxes[:,4]>=.6),('low',(boxes[:,4]<.6)&(boxes[:,4]>=.1))]:
                if stage=='low' and r['gap']>2:continue
                local=np.flatnonzero(mask&((overlap>=.1)|(dist<=2.25)));local=local[np.argsort(-overlap[local],kind='stable')[:8]]
                known=[int(j) for j in local if labels[j][0] is not None];counts['unknown_candidates']+=len(local)-len(known)
                positive=[j for j in known if labels[j][0]==int(gid)]
                if not positive:counts['no_positive']+=1;continue
                if len(known)<2:counts['no_competition']+=1;continue
                quality=np.array([labels[j][1] if j in positive else 0 for j in known]);target=np.zeros(len(known),np.float32);pos=np.array([j in positive for j in known]);z=quality[pos]/.1;z=np.exp(z-z.max());target[pos]=z/z.sum()
                group=dict(record_path=r['path'],partition=part,scene=scene,source_frame=r['source_frame'],current_frame=r['current_frame'],gap=r['gap'],row=row,source_GT=int(gid),stage=stage,
                    candidate_boxes=norm[known].astype(np.float32).tolist(),candidate_indices=known,candidate_GT=[labels[j][0] for j in known],candidate_GT_IoU=[labels[j][1] for j in known],target=target.tolist(),
                    hard_identity=bool((~pos).any()),same_person_duplicates=int(pos.sum())>1)
                groups.append(group);counts['retained']+=1
        audit.append(dict(partition=part,scene=scene,source_frame=r['source_frame'],current_frame=r['current_frame'],**counts));records.append(r)
        if len(records)%50==0:print('pairs',len(records),'groups',len(groups),flush=True)
    q.save(q.OUT/'association_groups.json',groups);q.write(q.OUT/'data_audit.csv',audit);summary={p:dict(groups=sum(g['partition']==p for g in groups),hard_identity=sum(g['partition']==p and g['hard_identity'] for g in groups),same_person_duplicates=sum(g['partition']==p and g['same_person_duplicates'] for g in groups),source_people=len({(g['scene'],g['source_GT']) for g in groups if g['partition']==p}),image_pairs=len({g['record_path'] for g in groups if g['partition']==p})) for p in ['train','validation']}
    assert summary['train']['groups']>0 and summary['validation']['groups']>0;q.save(q.OUT/'data_checks.json',dict(summary=summary,GT_only_loss_labels=True,all_sources_unique_valid_GT=True,unknown_candidates_excluded=True,candidate_forward_warm_detector_hash=q.source.detector_hash(m),groups_sha256=q.digest(q.OUT/'association_groups.json')));print('ASSOCIATION DATA COMPLETE',summary,flush=True)
if __name__=='__main__':main()
