"""Causal baseline rollouts; add GT labels only after each entire scene finishes."""
import ce_config as q
from ce_tracker import tracker_class
import json,torch,numpy as np
import contexts,runtime
from box_metrics import iou

def owner(box,frame,gt):
    rr=gt[gt[:,0]==frame];b=rr[:,2:6].copy();b[:,2:]+=b[:,:2];ov=iou([box],b)[0]
    valid=(rr[:,6]!=0)&(rr[:,7]==1)&(rr[:,4]>0)&(rr[:,5]>0)
    if ((ov>=.5)&~valid).any():return None
    k=np.flatnonzero((ov>=.5)&valid);return int(rr[k[0],1]) if len(k)==1 else None

def main():
    plan=q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);q.old.cv2.setNumThreads(1)
    m,_=q.c.load(__import__('pathlib').Path(plan['checkpoint']['path']));m.eval().requires_grad_(False);T=tracker_class();groups=[];audit=[]
    split=json.loads((q.c.ROOT/'official_controlled_comparison_review/split_info.json').read_text())
    def score(a,b):return m.identity_logits(torch.from_numpy(a)[:,None,:],torch.from_numpy(b)[None,:,:]).cpu().numpy()
    for part,scenes in [('train',['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']),('validation',['MOT17-09-FRCNN','MOT17-13-FRCNN'])]:
        for scene in scenes:
            info=split[scene];t=T(info['fps'],.2,score);snap=[];t.observer=snap.append;history={};maps={}
            for frame in range(1,info['first_original_frame']):
                tensor,tr=q.old.letterbox(q.c.DATA/scene/'img1'/f'{frame:06d}.jpg',640)
                with torch.no_grad():
                    raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=q.old.decode(pred,tr,.1)
                    norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/640;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/640
                    v=m.descriptors(p3,torch.from_numpy(norm).float()).numpy() if len(boxes) else np.empty((0,64),np.float32)
                    centers,_=runtime.correction_centers(m,t,history,maps,p3,q.old.virtual320(tr,640),info['fps'],1.)
                    t.update(boxes,v,centers);contexts.observe(t,boxes,history);maps[frame]=p3;maps={f:x for f,x in maps.items() if frame-f<8}
                if frame%150==0:print(part,scene,frame,'queries',len(snap),flush=True)
            # Inference above does not access GT.
            gt=np.loadtxt(q.c.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);counts={}
            for g in snap:
                owners=[owner(b,f,gt) for f,b,_ in g['history']];source=owners[-1]
                status='source_unknown_or_conflict'
                if source is not None and all(x==source for x in owners):
                    targets=[owner(b,g['frame'],gt) for b in g['boxes']]
                    status='unknown_candidate' if any(x is None for x in targets) else 'retained'
                    if status=='retained':
                        positive=np.array([x==source for x in targets],bool);labels=np.r_[positive,not positive.any()]
                        groups.append(dict(partition=part,scene=scene,frame=g['frame'],source_GT=source,stage=g['stage'],track_id=g['track_id'],
                            pair=g['pair'].tolist(),query=g['query'].tolist(),base=g['base'].tolist(),target=labels.tolist(),
                            no_match=bool(labels[-1]),hard_negative=bool(positive.any() and (~positive).any()),source_frame=int(g['history'][-1][0])))
                counts[status]=counts.get(status,0)+1
            audit.append(dict(partition=part,scene=scene,frames=frame,queries=len(snap),**counts));print(scene,'labelled',counts,flush=True)
    q.save(q.OUT/'groups.json',groups);q.write(q.OUT/'collection_audit.csv',audit)
    q.save(q.OUT/'data_checks.json',{p:dict(groups=sum(g['partition']==p for g in groups),no_match=sum(g['partition']==p and g['no_match'] for g in groups),hard_negative_groups=sum(g['partition']==p and g['hard_negative'] for g in groups),people=len({(g['scene'],g['source_GT']) for g in groups if g['partition']==p})) for p in ['train','validation']})
    print('COLLECTION COMPLETE',len(groups),flush=True)
if __name__=='__main__':main()
