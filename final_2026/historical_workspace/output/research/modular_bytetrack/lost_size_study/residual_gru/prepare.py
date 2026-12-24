"""Offline current-GT geometry supervision on an unchanged, causal F1 rollout."""
import csv,io,json
from collections import Counter,defaultdict
import numpy as np
import common as a
from residual_tracker import Tracker,Config
from residual_features import target,LIMITS


def main():
    a.freeze();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());matches=defaultdict(dict)
    for q in a.read(a.STUDY/'results/all_CLEAR_matches.csv'):
        if q['variant']=='F1_lost_size_hold':matches[q['sequence'],int(q['frame'])][int(q['track_id'])]=int(q['gt_id'])
    arrays={k:[] for k in ['base','history','lengths','targets','scenes','states','track_ids','frames']};audit=[];inventory=[];exact={}
    for scene,info in split.items():
        gt=np.loadtxt(a.c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        valid=gt[(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,8]>=.30)&(gt[:,4]>0)&(gt[:,5]>0)]
        truth={(int(q[0]),int(q[1])):np.r_[q[2:4],q[2:4]+q[4:6]] for q in valid}
        owner={};past=defaultdict(list);counts=Counter()
        def collect(base,hist,ll,refs,meta):
            for k,q in enumerate(meta):
                counts['observed_confirmed_predictions']+=1
                prior=owner.get(q['track_id']);known=[g for f,g in past[q['track_id']] if f in q['history_frames']]
                if prior is None or prior[1]!=q['last_seen'] or len(known)<2 or any(g!=prior[0] for g in known):
                    counts['excluded_source_unanchored']+=1;continue
                box=truth.get((q['frame'],prior[0]))
                if box is None:counts['excluded_current_GT_absent_or_low_visibility']+=1;continue
                y=target(refs[k],box);assert max(q['history_frames'])<q['frame']
                values=[base[k],hist[k],ll[k],y,scene,q['state'],q['track_id'],q['frame']]
                for name,value in zip(arrays,values,strict=True):arrays[name].append(value)
                counts['samples']+=1;counts[q['state']]+=1;counts['outside_residual_bounds']+=int(np.any(np.abs(y)>LIMITS))
                audit.append(dict(sequence=scene,frame=q['frame'],original_frame=info['first_original_frame']+q['frame']-1,
                    track_id=q['track_id'],gt_id=prior[0],source_state=q['state'],last_seen=q['last_seen'],
                    dx=float(y[0]),dy=float(y[1]),dlogw=float(y[2]),dlogh=float(y[3])))
        tracker=Tracker(Config(low_recovery_gap=1,hold_lost_size=True,max_missed=info['fps']),observer=collect,fps=info['fps'])
        cache=a.SOURCE/'cache'/(scene+'.npz');assert a.sha(cache)==json.loads(cache.with_suffix('.json').read_text())['cache_sha256']
        with np.load(cache) as z:boxes,offsets=z['boxes'],z['offsets']
        rows=[]
        for frame,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            for f,tid,x,y,r,b,s in tracker.update(boxes[lo:hi]):rows.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
            for tid,gid in matches[scene,frame].items():owner[tid]=(gid,frame);past[tid].append((frame,gid))
            tracker.events.clear();tracker.geometry_audit.clear();tracker.recovery_candidates.clear()
        stream=io.StringIO(newline='');csv.writer(stream).writerows(rows)
        assert stream.getvalue().encode()==(a.STUDY/'results/MOT17/trackers/F1_lost_size_hold/data'/(scene+'.txt')).read_bytes()
        exact[scene]=True;inventory.append(dict(sequence=scene,**counts));print(scene,dict(counts),flush=True)
    arrays={k:np.array(v) for k,v in arrays.items()};assert len(arrays['base']) and (arrays['states']=='lost').any()
    np.savez_compressed(a.OUT/'training_geometry.npz',**arrays)
    a.write(a.OUT/'data_inventory.csv',inventory);a.write(a.OUT/'label_audit.csv',audit)
    a.save(a.OUT/'data_checks.json',dict(collection_exports_exact=exact,samples=len(arrays['base']),
        lost_samples=int((arrays['states']=='lost').sum()),active_samples=int((arrays['states']=='tracked').sum()),
        training_geometry_sha256=a.sha(a.OUT/'training_geometry.npz'),past_only_features=True,GT_labels_only=True))
    a.verify()


if __name__=='__main__':main()
