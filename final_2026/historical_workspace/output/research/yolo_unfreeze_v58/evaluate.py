import common as c
import numpy as np,csv,json
from scipy.optimize import linear_sum_assignment
def main():
 p=c.prepare();phase='validation_development_half';entries=p['evaluation_inputs'];methods=[f'{a}_s{s}' for s in p['seeds'] for a in p['arms']];n=c.module('v58_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=c.OUT;n.LAYOUT={'splits':{phase:{e['sequence']:e['info'] for e in entries}}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:i['validation_frames'] for s,i in split.items()});return cls(cfg)
 n.dataset=dataset;n.evaluate_tracking(phase,methods,cls,metrics)
 # Rank IDs for detection-only preprocessed evaluation; no identity metric claimed.
 root=c.OUT/'detection/MOT17/trackers'
 for method in methods:
  for e in entries:
   cp=c.OUT/'cache'/method/f'{e["sequence"]}.npz'
   with np.load(cp) as z:boxes=z['boxes'];offsets=z['offsets']
   rows=[]
   for f,(a,b) in enumerate(zip(offsets[:-1],offsets[1:]),1):
    rows.extend([f,k+1,x,y,x2-x,y2-y,sc,-1,-1,-1] for k,(x,y,x2,y2,sc) in enumerate(boxes[a:b]))
   target=root/method/'data'/f'{e["sequence"]}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
 ds=dataset(cls,root,{e['sequence']:e['info'] for e in entries},methods);out=[]
 for method in methods:
  total=np.zeros(3,dtype=np.int64)
  for e in entries:
   d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,e['sequence']),'pedestrian');counts=np.zeros(3,dtype=np.int64)
   for g,t,sim in zip(d['gt_ids'],d['tracker_ids'],d['similarity_scores']):
    a,b=linear_sum_assignment(np.where(sim>=.5,1.+sim*.0001,0),maximize=True);tp=int((sim[a,b]>=.5).sum());counts+=np.array([tp,len(t)-tp,len(g)-tp])
   total+=counts;tp,fp,fn=map(int,counts);out.append(dict(sequence=e['sequence'],variant=method,TP=tp,FP=fp,FN=fn,precision=100*tp/max(1,tp+fp),recall=100*tp/max(1,tp+fn)))
  tp,fp,fn=map(int,total);out.append(dict(sequence='COMBINED_SEQ',variant=method,TP=tp,FP=fp,FN=fn,precision=100*tp/max(1,tp+fp),recall=100*tp/max(1,tp+fn)));assert tp+fn==6035
 c.write(c.OUT/'detection_metrics.csv',out);print('DETECTION AND TRACKING EVALUATION COMPLETE',flush=True)
if __name__=='__main__':main()
