"""Reproduce actual V5 queries, recover observed boxes/times, label offline."""
import config_id as c
import sys,json,hashlib
sys.path.insert(0,str(c.V5))
from tracker import Tracker
from collect import snapshot,unique_owner
from audit_claimed_people import key
import torch,numpy as np

def main():
    c.freeze();torch.set_num_threads(1)
    groups=json.loads((c.V5/'results/groups.json').read_text());known={key(g['scene'],g['frame'],g['pair'],g['query'],g['source_vector'],g['candidate_vectors']):g for g in groups}
    recovered={};inventory=[]
    allsplit=json.loads(c.prior.prior.base.SPLIT.read_text())
    for scene in c.prior.prior.base.TRAIN+c.prior.prior.base.VALIDATION:
        z=np.load(c.V5/'results/source_caches'/f'{scene}.npz');snapshots=[]
        trackers={mode:Tracker(allsplit[scene]['fps'],mode=mode,observer=snapshot(scene,mode,snapshots)) for mode in ['off','heuristic']}
        for start,end in zip(z['offsets'][:-1],z['offsets'][1:]):
            for t in trackers.values():t.update(z['boxes'][start:end],z['vectors'][start:end])
        gt=np.loadtxt(c.prior.prior.base.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        for q in snapshots:
            if not len(q['pair']):continue
            k=key(scene,q['frame'],q['pair'],q['query'],q['source_vector'],q['candidate_vectors'])
            if k not in known:continue
            g=known[k];frame,box,_=q['history'][-1]
            assert all(unique_owner(b,f,gt)==g['source_GT'] for f,b,_ in q['history'])
            pairs=[]
            for j,label in enumerate(g['labels']):
                if label<0:continue
                candidate=q['candidate_boxes'][j];owner=unique_owner(candidate,q['frame'],gt)
                assert owner is not None and int(owner==g['source_GT'])==label
                pairs.append(dict(source_box=box.tolist(),candidate_box=candidate.tolist(),label=label,source_GT=g['source_GT'],candidate_GT=owner,IoU=g['pair'][j][0]))
            record=dict(group_id=g['group_id'],partition=g['partition'],scene=scene,source_frame=frame,current_frame=q['frame'],pairs=pairs,
                top_IoU_label=g['labels'][int(np.argmax(np.array(g['pair'])[:,0]))])
            if g['group_id'] in recovered:assert recovered[g['group_id']]==record
            recovered[g['group_id']]=record
        print(scene,'query replay complete',flush=True)
    assert len(recovered)==149
    batches={};seen=set();audits=[]
    for group in sorted(recovered.values(),key=lambda x:x['group_id']):
        for p in group['pairs']:
            sig=(group['scene'],group['source_frame'],group['current_frame'],tuple(p['source_box']),tuple(p['candidate_box']))
            if sig in seen:continue
            seen.add(sig);k=(group['partition'],group['scene'],group['source_frame'],group['current_frame'])
            batches.setdefault(k,[]).append(p)
            audits.append(dict(partition=group['partition'],scene=group['scene'],source_frame=group['source_frame'],current_frame=group['current_frame'],
                source_GT=p['source_GT'],candidate_GT=p['candidate_GT'],label=p['label'],group_id=group['group_id'],top_IoU_label=group['top_IoU_label']))
    for (part,scene,source,current),pairs in sorted(batches.items()):
        images=[];transforms=[];labels=[];batch_idx=[]
        gtpath=c.prior.prior.base.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2)
        for i,f in enumerate([source,current]):
            path=c.prior.prior.base.DATA/scene/'img1'/f'{f:06d}.jpg'
            tensor,tr=c.prior.prior.base.prior.source.image_runtime.letterbox(path);images.append(tensor[0]);transforms.append(tr)
            r=gt[(gt[:,0]==f)&(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,4]>0)&(gt[:,5]>0)]
            b=np.column_stack((r[:,2],r[:,3],r[:,2]+r[:,4],r[:,3]+r[:,5]))
            b[:,[0,2]]=(b[:,[0,2]]*tr['sx']+tr['left'])/320;b[:,[1,3]]=(b[:,[1,3]]*tr['sy']+tr['top'])/320
            b=np.clip(b,0,1);b=b[(b[:,2:]>b[:,:2]).all(1)]
            labels.append(np.c_[(b[:,:2]+b[:,2:])/2,b[:,2:]-b[:,:2]]);batch_idx.extend([i]*len(b))
        norm=[]
        for field,tr in [('source_box',transforms[0]),('candidate_box',transforms[1])]:
            b=np.array([p[field] for p in pairs],np.float32);b[:,[0,2]]=(b[:,[0,2]]*tr['sx']+tr['left'])/320;b[:,[1,3]]=(b[:,[1,3]]*tr['sy']+tr['top'])/320;norm.append(b)
        path=c.OUT/'pairs'/part/f'{scene}_{source:06d}_{current:06d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,img=(torch.stack(images).numpy()*255).round().astype(np.uint8),batch_idx=np.array(batch_idx,np.float32),
            cls=np.zeros((len(batch_idx),1),np.float32),bboxes=np.concatenate(labels).astype(np.float32),source_boxes=norm[0],candidate_boxes=norm[1],labels=np.array([p['label'] for p in pairs],np.float32))
        inventory.append(dict(partition=part,scene=scene,source_frame=source,current_frame=current,pairs=len(pairs),positive=sum(p['label'] for p in pairs),
            path=str(path.relative_to(c.OUT)),sha256=c.digest(path),gt_sha256=c.digest(gtpath)))
    c.save(c.OUT/'actual_groups.json',list(recovered.values()));c.write(c.OUT/'pair_labels.csv',audits)
    totals={part:dict(image_pairs=sum(r['partition']==part for r in inventory),labelled_pairs=sum(r['pairs'] for r in inventory if r['partition']==part),positive=sum(r['positive'] for r in inventory if r['partition']==part)) for part in ['train','validation']}
    c.save(c.OUT/'data_inventory.json',dict(records=inventory,totals=totals,all149_real_queries_reproduced=True,unknown_excluded=True,exact_pair_duplicates_removed=True,
        identity_semantics_not_recovery_eligibility=True,wrong_known_top_IoU_queries=sum(g['top_IoU_label']==0 for g in recovered.values())))
    print(totals,flush=True)
if __name__=='__main__':main()
