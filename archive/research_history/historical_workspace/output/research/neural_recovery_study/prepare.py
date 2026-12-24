"""Collect past/current-only features; GT supplies offline training labels only."""
import csv,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
import runtime as n
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';c=n.c

def main():
    cv2.setNumThreads(2);OUT.mkdir(exist_ok=True);c.m.verify_frozen_sources()
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(n.r.OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=['control'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});dataset=cls(cfg)
    bases=[];histories=[];lengths=[];labels=[];scenes=[];metadata=[];summary=[];checks={}
    for scene,info in split.items():
        data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data('control',scene),'pedestrian')
        matched=[{} for _ in range(info['validation_frames'])]
        metrics[0].observe_match=lambda f,t,g,v,sw:matched[f-1].__setitem__(t,g)
        metrics[0].eval_sequence(data)
        gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        per_frame={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)}
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        reference=n.r.OUT/'MOT17/trackers/control/data'/(scene+'.txt');record=json.loads(reference.with_suffix('.json').read_text())
        assert c.m.study.sha256(cache)==record['cache_sha256'] and c.m.study.sha256(reference)==record['prediction_sha256']
        expected=np.loadtxt(reference,delimiter=',',ndmin=2);mod,t=n.create_base('recovery',info['fps']);owner={};past=defaultdict(list);counts=Counter();rows=[]
        def collect(tracks,dets,pred,min_iou,min_scores):
            pairs,b,h,ll,ov=n.features(tracks,dets,pred,t.frame,info['fps'])
            if not pairs:return []
            current=per_frame[t.frame];valid=(current[:,6]!=0)&(current[:,7]==1)
            for k,(i,j) in enumerate(pairs):
                track,det=tracks[i],dets[j];prior=owner.get(track.id);why='usable';label=-1;target=''
                hist=past[track.id][-5:]
                if prior is None or prior[1]!=track.last_seen or len(hist)<2 or any(g!=prior[0] for f,g in hist):why='unknown_or_inconsistent_source_owner'
                else:
                    xx=current[:,2:6].copy();np.add(current[:,2],current[:,4],out=xx[:,2]);np.add(current[:,3],current[:,5],out=xx[:,3])
                    overlap=mod.iou_matrix(det.xyxy[None],xx)[0] if len(xx) else np.empty(0)
                    supporters=np.flatnonzero((overlap>=.5)&valid)
                    if ((overlap>=.5)&~valid).any():why='ignored_GT_overlap'
                    elif len(supporters)>1:why='multiple_valid_GT_overlap'
                    elif len(supporters)==1:
                        target=int(current[supporters[0],1]);label=int(target==prior[0])
                    else:label=0;why='negative_no_valid_GT_support'
                counts['candidates']+=1;counts[why]+=1
                if label>=0:
                    assert np.isfinite(b[k]).all() and np.isfinite(h[k]).all() and ll[k]>=1
                    bases.append(b[k]);histories.append(h[k]);lengths.append(ll[k]);labels.append(label);scenes.append(scene);counts['positive' if label else 'negative']+=1
                metadata.append(dict(sequence=scene,frame=t.frame,original_frame=info['first_original_frame']+t.frame-1,track_id=track.id,source_GT=prior[0] if prior else '',target_GT=target,label=label,label_reason=why,IoU=float(ov[i,j]),gap=t.frame-track.last_seen-1,score=det.score))
            return []  # Same no-recovery trajectory; no GT or label affects tracker state.
        mod.recovery_assign=collect
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            obs=t.update([mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[start:end]])
            for q in obs:
                x,y,xx,yy=q.detection.xyxy;rows.append([frame,q.track_id,x,y,xx-x,yy-y,q.detection.score,-1,-1,-1])
            for tid,gid in matched[frame-1].items():owner[tid]=(gid,frame);past[tid].append((frame,gid))
        assert np.array_equal(np.asarray(rows),expected),scene;checks[scene]=True
        summary.append(dict(sequence=scene,**counts));print(scene,dict(counts),flush=True)
    np.savez_compressed(OUT/'training_pairs.npz',base=np.stack(bases),history=np.stack(histories),lengths=np.array(lengths,dtype=np.int64),labels=np.array(labels,dtype=np.int64),scenes=np.array(scenes))
    c.c.write(OUT/'pair_label_audit.csv',metadata);c.c.write(OUT/'data_inventory.csv',summary)
    c.m.study.save_json(OUT/'data_checks.json',dict(no_recovery_exports_exact=checks,candidates=len(metadata),usable_labels=len(labels),positive=sum(labels),negative=len(labels)-sum(labels),GT_only_offline_labels=True,features=dict(base=n.BASE_NAMES,history=n.HIST_NAMES,history_steps=n.HISTORY),original_sources_unchanged=True))
    c.m.verify_frozen_sources();print('DATA PREPARATION COMPLETE',len(labels),'usable pairs',flush=True)
if __name__=='__main__':main()
