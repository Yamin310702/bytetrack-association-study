"""Observe more real candidate pairs while replaying F1 exactly unchanged."""
import csv,io,json
from collections import Counter,defaultdict
import numpy as np
import common as a
from collection_tracker import Tracker,Config
from assignment import iou_matrix


def main():
    a.freeze();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text())
    matches=defaultdict(dict)
    for q in a.read(a.STUDY/'results/all_CLEAR_matches.csv'):
        if q['variant']=='F1_lost_size_hold':matches[q['sequence'],int(q['frame'])][int(q['track_id'])]=int(q['gt_id'])
    old_meta=[q for q in a.read(a.PREVIOUS/'results/pair_label_audit.csv') if int(q['label'])>=0]
    old_keys={(q['sequence'],q['frame'],q['track_id'],q['det_index'],q['stage']):int(q['label']) for q in old_meta}
    with np.load(a.PREVIOUS/'results/training_pairs.npz') as f:old_features=f['base'].copy();old_hist=f['history'].copy()
    old_index={(q['sequence'],q['frame'],q['track_id'],q['det_index'],q['stage']):i for i,q in enumerate(old_meta)}
    base=[];history=[];lengths=[];labels=[];scenes=[];states=[];tids=[];frames=[];metadata=[];summary=[];exact={};retained=set()
    for scene,info in split.items():
        gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        gt_frame={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)}
        owner={};past=defaultdict(list);counts=Counter()
        def collect(bb,hh,ll,meta):
            current=gt_frame[meta[0]['frame']];valid=(current[:,6]!=0)&(current[:,7]==1)
            gbox=current[:,2:6].copy();gbox[:,2:]+=gbox[:,:2]
            allov=iou_matrix(segment[:,:4],gbox)
            for k,q in enumerate(meta):
                prior=owner.get(q['track_id']);known=[g for f,g in past[q['track_id']] if f in q['history_frames']]
                label=-1;target='';reason='unanchored_or_inconsistent_source'
                if prior is not None and prior[1]==q['last_seen'] and len(known)>=2 and all(g==prior[0] for g in known):
                    ov=allov[q['det_index']];support=np.flatnonzero((ov>=.5)&valid)
                    if ((ov>=.5)&~valid).any():reason='ignored_GT_overlap'
                    elif len(support)>1:reason='multiple_valid_GT_support'
                    elif len(support)==1:
                        target=int(current[support[0],1]);label=int(target==prior[0]);reason='same_GT' if label else 'other_GT'
                    else:label=0;reason='no_valid_GT_support'
                counts['candidate_pairs']+=1;counts[reason]+=1;counts[q['source_state']+'_candidates']+=1
                key=(scene,str(q['frame']),str(q['track_id']),str(q['det_index']),q['stage'])
                if label>=0:
                    if key in old_keys:
                        assert label==old_keys[key];ix=old_index[key]
                        assert np.array_equal(bb[k],old_features[ix]) and np.array_equal(hh[k],old_hist[ix])
                        retained.add(key)
                    base.append(bb[k]);history.append(hh[k]);lengths.append(ll[k]);labels.append(label)
                    scenes.append(scene);states.append(q['source_state']);tids.append(q['track_id']);frames.append(q['frame'])
                    counts['positive' if label else 'negative']+=1;counts[q['source_state']+('_positive' if label else '_negative')]+=1
                metadata.append(dict(sequence=scene,frame=q['frame'],original_frame=info['first_original_frame']+q['frame']-1,
                    stage=q['stage'],source_state=q['source_state'],track_id=q['track_id'],det_index=q['det_index'],
                    IoU=q['IoU'],source_GT=prior[0] if prior else '',target_GT=target,label=label,label_reason=reason))
            return np.ones(len(bb))
        t=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),pair_scorer=collect,fps=info['fps'])
        cache=a.SOURCE/'cache'/(scene+'.npz');assert a.sha(cache)==json.loads(cache.with_suffix('.json').read_text())['cache_sha256']
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        rows=[]
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            segment=boxes[start:end]
            for fr,tid,x,y,r,b,s in t.update(segment):rows.append([fr,tid,x,y,r-x,b-y,s,-1,-1,-1])
            for tid,gid in matches[scene,frame].items():owner[tid]=(gid,frame);past[tid].append((frame,gid))
            t.neural_candidates.clear();t.events.clear();t.geometry_audit.clear();t.recovery_candidates.clear()
        stream=io.StringIO(newline='');csv.writer(stream).writerows(rows)
        assert stream.getvalue().encode()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
        exact[scene]=True;summary.append(dict(sequence=scene,**counts));print(scene,dict(counts),flush=True)
    assert len(retained)==len(old_keys)==233
    np.savez_compressed(a.OUT/'training_pairs.npz',base=np.stack(base),history=np.stack(history),lengths=np.array(lengths,np.int64),
        labels=np.array(labels,np.int64),scenes=np.array(scenes),source_states=np.array(states),track_ids=np.array(tids,np.int64),frames=np.array(frames,np.int64))
    a.write(a.OUT/'pair_label_audit.csv',metadata);a.write(a.OUT/'data_inventory.csv',summary)
    a.save(a.OUT/'data_checks.json',dict(all7_collection_exports_exact=exact,candidates=len(metadata),labeled=len(labels),
        positive=sum(labels),negative=len(labels)-sum(labels),all233_original_pairs_labels_and_features_exact=True,
        active_positive=sum(label==1 and state=='tracked' for label,state in zip(labels,states,strict=True)),
        active_negative=sum(label==0 and state=='tracked' for label,state in zip(labels,states,strict=True)),
        unlabelled=len(metadata)-len(labels),training_pairs_sha256=a.sha(a.OUT/'training_pairs.npz'),GT_only_offline=True))
    a.verify();print('EXPANDED REAL LABELS',len(labels),'positive',sum(labels),'negative',len(labels)-sum(labels),flush=True)


if __name__=='__main__':main()
