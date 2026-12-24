"""Collect causal F1 pair features; conservative GT labels are strictly offline."""
import io,json,csv
from collections import Counter,defaultdict
import numpy as np
import common as a
from neural_tracker import Tracker,Config


def main():
    a.freeze();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
    matches=defaultdict(dict)
    for q in a.read(a.STUDY/'results/all_CLEAR_matches.csv'):
        if q['variant']=='F1_lost_size_hold':matches[q['sequence'],int(q['frame'])][int(q['track_id'])]=int(q['gt_id'])
    bases=[];histories=[];lengths=[];labels=[];scenes=[];metadata=[];inventory=[];exact={}
    for scene,info in split.items():
        raw=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        gt_byframe={f:raw[raw[:,0]==f] for f in range(1,info['validation_frames']+1)}
        owner={};past=defaultdict(list);counts=Counter()
        def collect(base,history,ll,meta):
            for k,q in enumerate(meta):
                prior=owner.get(q['track_id']);known=[g for f,g in past[q['track_id']] if f in q['history_frames']]
                label=-1;target='';reason='unanchored_or_inconsistent_source'
                if prior is not None and prior[1]==q['last_seen'] and len(known)>=2 and all(g==prior[0] for g in known):
                    gt=gt_byframe[q['frame']];valid=(gt[:,6]!=0)&(gt[:,7]==1)
                    det=segment[q['det_index'],:4]
                    boxes=gt[:,2:6].copy();boxes[:,2:]+=boxes[:,:2]
                    from assignment import iou_matrix
                    ov=iou_matrix([det],boxes)[0];support=np.flatnonzero((ov>=.5)&valid)
                    if ((ov>=.5)&~valid).any():reason='ignored_GT_overlap'
                    elif len(support)>1:reason='multiple_valid_GT_support'
                    elif len(support)==1:
                        target=int(gt[support[0],1]);label=int(target==prior[0]);reason='same_GT' if label else 'other_GT'
                    else:label=0;reason='no_valid_GT_support'
                counts['candidate_pairs']+=1;counts[reason]+=1
                if label>=0:
                    assert max(q['history_frames'])<q['frame'] and np.isfinite(base[k]).all()
                    bases.append(base[k]);histories.append(history[k]);lengths.append(ll[k]);labels.append(label);scenes.append(scene)
                    counts['positive' if label else 'negative']+=1
                metadata.append(dict(sequence=scene,frame=q['frame'],original_frame=info['first_original_frame']+q['frame']-1,
                    stage=q['stage'],track_id=q['track_id'],det_index=q['det_index'],IoU=q['IoU'],
                    source_GT=prior[0] if prior else '',target_GT=target,label=label,label_reason=reason))
            return np.ones(len(base))  # Label/GT cannot change the F1 trajectory.
        t=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),pair_scorer=collect,fps=info['fps'])
        cache=a.SOURCE/'cache'/(scene+'.npz');meta=json.loads(cache.with_suffix('.json').read_text())
        assert a.sha(cache)==meta['cache_sha256']
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        rows=[]
        for frame,(start,stop) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            segment=boxes[start:stop]
            for fr,tid,x,y,r,b,s in t.update(segment):rows.append([fr,tid,x,y,r-x,b-y,s,-1,-1,-1])
            for tid,gid in matches[scene,frame].items():owner[tid]=(gid,frame);past[tid].append((frame,gid))
        stream=io.StringIO(newline='');csv.writer(stream).writerows(rows)
        assert stream.getvalue().encode()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
        exact[scene]=True;inventory.append(dict(sequence=scene,**counts));print(scene,dict(counts),flush=True)
    assert bases and len(set(labels))==2
    np.savez_compressed(a.OUT/'training_pairs.npz',base=np.stack(bases),history=np.stack(histories),
        lengths=np.array(lengths,np.int64),labels=np.array(labels,np.int64),scenes=np.array(scenes))
    a.write(a.OUT/'pair_label_audit.csv',metadata);a.write(a.OUT/'data_inventory.csv',inventory)
    a.save(a.OUT/'data_checks.json',dict(all7_collection_exports_exact=exact,candidates=len(metadata),
        labeled=len(labels),positive=sum(labels),negative=len(labels)-sum(labels),
        past_only_features=True,GT_does_not_change_rollout=True,training_pairs_sha256=a.sha(a.OUT/'training_pairs.npz')))
    a.verify();print('LABELED PAIRS',len(labels),'positive',sum(labels),'negative',len(labels)-sum(labels),flush=True)


if __name__=='__main__':main()
