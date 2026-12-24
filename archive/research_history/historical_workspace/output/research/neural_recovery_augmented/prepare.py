"""Training-only synthetic detector degradations. Offline GT labels never affect rollout."""
import csv,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,cv2
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as e
c=e.c
POLICIES=[('clean',0.,0.,0),('light101',.05,.20,101),('light102',.05,.20,102),('moderate201',.10,.35,201),('moderate202',.10,.35,202)]
def degrade(data,drop,demote,seed):
 boxes,offsets,features=data;rng=np.random.default_rng(seed);keep=rng.random(len(boxes))>=drop;change=rng.random(len(boxes))<demote;bb=boxes.copy();bb[(bb[:,4]>=.6)&change,4]=.2;idx=np.flatnonzero(keep);new_offsets=np.concatenate(([0],np.cumsum([int(keep[a:z].sum()) for a,z in zip(offsets[:-1],offsets[1:],strict=True)])));return (bb[idx],new_offsets,{k:v[idx] for k,v in features.items()}),idx

def main():
 cv2.setNumThreads(2);split=json.loads((c.ARCHIVE/'split_info.json').read_text());cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=[p[0] for p in POLICIES],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()})
 allbase=[];allhist=[];alllen=[];ally=[];allscene=[];allpolicy=[];audit=[];inventory=[];checks={}
 for si,(scene,info) in enumerate(split.items()):
  original=e.load_features(scene);gt=np.loadtxt(c.OUT/'common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2);perframe={f:gt[gt[:,0]==f] for f in range(1,info['validation_frames']+1)}
  for policy,drop,demote,seed in POLICIES:
   data,indices=degrade(original,drop,demote,seed+si*1000);boxes,offsets,_=data;mod,t=e.create_base(scene,info['fps'],data,'reid');records=[];rows=[]
   def collect(tracks,dets,pred,min_iou,min_scores):
    pairs,b,h,ll,ov=e.pair_features(tracks,dets,pred,t.frame,info['fps'],'reid')
    for k,(i,j) in enumerate(pairs):
     track=tracks[i];records.append(dict(frame=t.frame,tid=track.id,last_seen=track.last_seen,history_frames=[f for f,_,_ in track.observed_history],box=dets[j].xyxy.copy(),base=b[k].copy(),history=h[k].copy(),length=int(ll[k]),gap=t.frame-track.last_seen-1))
    return []
   mod.recovery_assign=collect
   for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
    for q in t.update([mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:z]]):
     left,top,right,bottom=q.detection.xyxy;rows.append([frame,q.track_id,left,top,right-left,bottom-top,q.detection.score,-1,-1,-1])
   path=OUT/'MOT17/trackers'/policy/'data'/(scene+'.txt');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
   if policy=='clean':assert path.read_bytes()==(ROOT/'neural_recovery_study/results/MOT17/trackers/none/data'/(scene+'.txt')).read_bytes();checks[scene]=True
   localcfg=dict(cfg);localcfg.update(TRACKERS_TO_EVAL=[policy],SEQ_INFO={scene:info['validation_frames']});dataset=cls(localcfg)
   data_eval=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(policy,scene),'pedestrian');matched={};past=defaultdict(list)
   def observe(frame,tid,gid,iou,sw):matched[frame,tid]=gid;past[tid].append((frame,gid))
   metrics[0].observe_match=observe;metrics[0].eval_sequence(data_eval);counts=Counter()
   for rec in records:
    frame,tid=rec['frame'],rec['tid'];source=matched.get((rec['last_seen'],tid));hist=[(f,g) for f,g in past[tid] if f<frame][-5:];label=-1;target='';why='usable';current=perframe[frame]
    if source is None or len(hist)<2 or any(g!=source for _,g in hist):why='unknown_or_inconsistent_source_owner'
    else:
     valid=(current[:,6]!=0)&(current[:,7]==1);xx=current[:,2:6].copy();np.add(current[:,2],current[:,4],out=xx[:,2]);np.add(current[:,3],current[:,5],out=xx[:,3]);overlap=mod.iou_matrix(rec['box'][None],xx)[0] if len(xx) else np.empty(0);support=np.flatnonzero((overlap>=.5)&valid)
     if ((overlap>=.5)&~valid).any():why='ignored_GT_overlap'
     elif len(support)>1:why='multiple_valid_GT_overlap'
     elif len(support)==1:target=int(current[support[0],1]);label=int(source==target)
     else:label=0;why='negative_no_valid_GT_support'
    counts['candidates']+=1;counts[why]+=1
    if label>=0:
     assert max(rec['history_frames'])<frame and rec['last_seen']<frame;allbase.append(rec['base']);allhist.append(rec['history']);alllen.append(rec['length']);ally.append(label);allscene.append(scene);allpolicy.append(policy);counts['positive' if label else 'negative']+=1
    audit.append(dict(scene=scene,policy=policy,frame=frame,track_id=tid,source_GT=source if source is not None else '',target_GT=target,label=label,label_reason=why,IoU=float(rec['base'][0]),similarity=float(rec['base'][-2]),gap=rec['gap']))
   inventory.append(dict(scene=scene,policy=policy,drop_probability=drop,high_score_demote_probability=demote,rng_seed=seed+si*1000,**counts));print(scene,policy,dict(counts),flush=True)
 base=np.stack(allbase);history=np.stack(allhist);lengths=np.array(alllen,dtype=np.int64);labels=np.array(ally,dtype=np.int64);scenes=np.array(allscene);policies=np.array(allpolicy)
 with np.load(ROOT/'neural_recovery_reid/results/training_pairs_reid.npz') as old:
  clean=policies=='clean'
  for key,arr in [('base',base),('history',history),('lengths',lengths),('labels',labels),('scenes',scenes)]:assert np.array_equal(arr[clean],old[key]),key
 np.savez_compressed(OUT/'training_pairs.npz',base=base,history=history,lengths=lengths,labels=labels,scenes=scenes,policies=policies)
 c.c.write(OUT/'pair_label_audit.csv',audit);c.c.write(OUT/'data_inventory.csv',inventory);c.m.study.save_json(OUT/'data_checks.json',dict(clean_controls_exact=checks,original517_labels_features_exact=True,total_labels=len(labels),clean_labels=int(clean.sum()),synthetic_labels=int((~clean).sum()),positive=int(labels.sum()),negative=int(len(labels)-labels.sum()),GT_only_offline=True,future_not_in_features=True,synthetic_not_independent_real_examples=True,policies=POLICIES));c.m.verify_frozen_sources()
if __name__=='__main__':main()
