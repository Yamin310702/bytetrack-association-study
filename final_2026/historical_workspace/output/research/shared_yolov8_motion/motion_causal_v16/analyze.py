"""Offline GT interpretation only, plus first-stage gate/ranking diagnostics."""
from pathlib import Path
import json,csv,sys,os
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_causal16_matplotlib'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';DATA=Path('/Users/yaminmyataung/Downloads/MOT17/train')
sys.path.insert(0,str(HERE.parent/'resolution_v12'));from box_metrics import iou
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False))
def write(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def owner(box,frame,gt):
    r=gt[gt[:,0]==frame];b=r[:,2:6].copy();b[:,2:]+=b[:,:2];v=iou([box],b)[0];valid=(r[:,6]!=0)&(r[:,7]==1)&(r[:,4]>0)&(r[:,5]>0)
    hits=np.flatnonzero((v>=.5)&valid)
    if ((v>=.5)&~valid).any():return dict(id=None,status='distractor_overlap')
    if len(hits)==1:return dict(id=int(r[hits[0],1]),status='unique_valid_GT',IoU=float(v[hits[0]]))
    return dict(id=None,status='multiple_valid_GT' if len(hits)>1 else 'no_valid_GT_at_IoU05',valid_hits=[dict(id=int(r[k,1]),IoU=float(v[k])) for k in hits])
def first_stage(c):
    for stage in ['high','low','recovery','confirmation']:
        a=next((x for x in c['off_trace'] if x['stage']==stage),None);b=next((x for x in c['on_trace'] if x['stage']==stage),None)
        if a and b and set(map(tuple,a['pairs']))!=set(map(tuple,b['pairs'])):
            assert a['track_ids']==b['track_ids'] and a['det_indices']==b['det_indices'];return a,b
    raise AssertionError('Semantic fork has no differing nonempty stage')
def main():
    plan=json.loads((OUT/'plan.json').read_text());cases=[];edges=[];affected=[]
    for path in sorted((OUT/'cases').glob('*.json')):
        c=json.loads(path.read_text());key=path.stem
        if c.get('no_semantic_fork'):
            cases.append(dict(seed=c['seed'],scene=c['scene'],relative_frame='',original_frame='',stage='no fork',classification='no association difference',changed_gates=0,single_sufficient_tracks='',single_necessary_tracks=''));continue
        a,b=first_stage(c);off=np.array(a['iou']);on=np.array(b['iou']);gate=off>=a['minimum'];newgate=on>=b['minimum'];changed=np.argwhere(gate!=newgate)
        offpairs=set(map(tuple,a['pairs']));onpairs=set(map(tuple,b['pairs']));chosen=offpairs.symmetric_difference(onpairs)
        classification='gate crossing' if len(changed) else 'IoU ranking / global competition'
        sufficient=[r['track_id'] for r in c['single_correction_controls'] if r['alone_equals_full_on']];necessary=[r['track_id'] for r in c['single_correction_controls'] if r['removing_restores_off']]
        gt=np.loadtxt(DATA/c['scene']/'gt/gt.txt',delimiter=',',ndmin=2);offset=plan['splits'][c['scene']]['first_original_frame']-1;boxes=np.array(c['detections']);before={r['id']:r for r in c['prestate']['tracks']}
        labels={int(k):owner(v[:4],c['original_frame'],gt) for k,v in enumerate(boxes)};sourceowners={}
        for tid in a['track_ids']:
            obs=before[tid]['history'][-2:];owners=[owner(box,offset+f,gt) for f,box,score in obs];ids=[x['id'] for x in owners];sourceowners[tid]=ids[-1] if len(ids)>=2 and ids[0] is not None and len(set(ids))==1 else None
        for i,j in changed:
            tid=a['track_ids'][int(i)];det=a['det_indices'][int(j)];edges.append(dict(case=key,seed=c['seed'],scene=c['scene'],original_frame=c['original_frame'],stage=a['stage'],track_id=tid,det_index=det,off_IoU=float(off[i,j]),on_IoU=float(on[i,j]),threshold=a['minimum'],off_allowed=bool(gate[i,j]),on_allowed=bool(newgate[i,j]),source_GT=sourceowners[tid],candidate_GT=labels[det]['id'],candidate_status=labels[det]['status'],selected_off=(tid,det) in offpairs,selected_on=(tid,det) in onpairs))
        rows=[]
        for tid in sorted({p[0] for p in chosen}):
            offdet=next((d for t,d in a['pairs'] if t==tid),None);ondet=next((d for t,d in b['pairs'] if t==tid),None)
            r=dict(case=key,track_id=tid,source_GT=sourceowners[tid],off_detection=offdet,on_detection=ondet,off_candidate_GT=labels[offdet]['id'] if offdet is not None else None,on_candidate_GT=labels[ondet]['id'] if ondet is not None else None,
                off_owner_status=labels[offdet]['status'] if offdet is not None else 'no match in this stage',on_owner_status=labels[ondet]['status'] if ondet is not None else 'no match in this stage')
            affected.append(r);rows.append(r)
        analysis=dict(case=key,stage=a['stage'],threshold=a['minimum'],classification=classification,source_GT_ids={str(k):v for k,v in sourceowners.items()},candidate_GT=labels,changed_edges=[r for r in edges if r['case']==key],affected_tracks=rows,single_sufficient_tracks=sufficient,single_necessary_tracks=necessary,
            GT_only_offline=True,prestate_identical=c['prestate_exact'])
        save(OUT/'analysis'/f'{key}.json',analysis)
        cases.append(dict(seed=c['seed'],scene=c['scene'],relative_frame=c['frame'],original_frame=c['original_frame'],stage=a['stage'],classification=classification,changed_gates=len(changed),single_sufficient_tracks=','.join(map(str,sufficient)),single_necessary_tracks=','.join(map(str,necessary))))
        # Selected affected rows and detection columns, with full matrices kept in case JSON.
        tids=sorted({p[0] for p in chosen});dids=sorted({p[1] for p in chosen});ii=[a['track_ids'].index(x) for x in tids];jj=[a['det_indices'].index(x) for x in dids]
        fig,axes=plt.subplots(1,2,figsize=(max(7,len(dids)*1.9),max(3.6,len(tids)*.85+2)))
        for ax,array,title,pairs in zip(axes,[off,on],['Motion OFF','Motion ON'],[offpairs,onpairs]):
            part=array[np.ix_(ii,jj)];im=ax.imshow(part,vmin=0,vmax=1,cmap='YlGnBu');ax.set_xticks(range(len(dids)),[f'D{x}' for x in dids]);ax.set_yticks(range(len(tids)),[f'T{x}' for x in tids]);ax.set_title(title)
            for row,tid in enumerate(tids):
                for col,det in enumerate(dids):
                    v=part[row,col];ax.text(col,row,f'{v:.4f}'+('\nMATCH' if (tid,det) in pairs else '\nallowed' if v>=a['minimum'] else '\nblocked'),ha='center',va='center',fontsize=9,color='white' if v>.6 else '#173548')
        fig.suptitle(f'{c["scene"]} seed {c["seed"]} | original frame {c["original_frame"]}\n{a["stage"]} minimum IoU {a["minimum"]:.2f}',fontsize=12);fig.tight_layout(rect=(0,0,1,.85));fig.savefig(OUT/f'{key}_iou.png',dpi=170);plt.close(fig)
        # Image crop: predictions are association boxes; GT used only for interpretation.
        image=np.array(Image.open(DATA/c['scene']/'img1'/f'{c["original_frame"]:06d}.jpg').convert('RGB'))
        focus=[x for x in sufficient if x in tids] or tids[:1];drawdets=dids;coords=[boxes[d,:4] for d in drawdets]
        for tid in focus:coords.extend([np.array(a['predictions'][a['track_ids'].index(tid)]),np.array(b['predictions'][b['track_ids'].index(tid)])])
        coords=np.array(coords);lo=coords[:,:2].min(0);hi=coords[:,2:4].max(0);margin=np.maximum((hi-lo)*.2,35);lo=np.maximum(lo-margin,0);hi=np.minimum(hi+margin,[image.shape[1],image.shape[0]])
        fig,axes=plt.subplots(1,2,figsize=(12,5.6))
        for ax,trace,title,color,pairs in zip(axes,[a,b],['Motion OFF','Motion ON'],['#4277c4','#df7f31'],[offpairs,onpairs]):
            ax.imshow(image);ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_title(title);ax.axis('off')
            for d in drawdets:
                x,y,x2,y2=boxes[d,:4];ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor='#d33874',linestyle=':',lw=2));gtlabel=f'G{labels[d]["id"]}' if labels[d]['id'] is not None else 'GT uncertain';label=f'D{d} score {boxes[d,4]:.3f} / {gtlabel}'
                ax.text(x,y-4,label,fontsize=8,color='white',bbox=dict(facecolor='#7e1e49',alpha=.8,edgecolor='none'))
            for tid in focus:
                x,y,x2,y2=trace['predictions'][trace['track_ids'].index(tid)];ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor=color,lw=2));match=next((d for t,d in pairs if t==tid),None)
                sourcelabel=f'G{sourceowners[tid]}' if sourceowners[tid] is not None else 'GT uncertain'
                ax.text(x,y2+13,f'T{tid} source {sourcelabel} -> '+(f'D{match}' if match is not None else 'unmatched'),fontsize=9,color='white',bbox=dict(facecolor=color,alpha=.9,edgecolor='none'))
                gid=sourceowners[tid]
                if gid is not None:
                    rr=gt[(gt[:,0]==c['original_frame'])&(gt[:,1]==gid)]
                    if len(rr):gx,gy,gw,gh=rr[0,2:6];ax.add_patch(Rectangle((gx,gy),gw,gh,fill=False,edgecolor='#31a354',linestyle='--',lw=1.5))
        fig.suptitle(f'First association fork | original frame {c["original_frame"]}\nBlue/orange: predicted association box; pink: detection; green dashed: GT',fontsize=12);fig.tight_layout(rect=(0,0,1,.9));fig.savefig(OUT/f'{key}_frame.png',dpi=170);plt.close(fig)
    write(OUT/'first_forks.csv',cases);write(OUT/'gate_crossings.csv',edges);write(OUT/'affected_tracks.csv',affected);save(OUT/'analysis_checks.json',dict(all_first_stages_common_pool_verified=True,all_interpretation_GT_offline=True,cases=len(cases),forks=sum(r['stage']!='no fork' for r in cases)));print('FIRST FORK ANALYSIS COMPLETE',len(cases))
if __name__=='__main__':main()
