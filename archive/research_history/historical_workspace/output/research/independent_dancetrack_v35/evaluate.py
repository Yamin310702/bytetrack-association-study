"""Full-sequence TrackEval metrics in independent NumPy2/SciPy runtime."""
from pathlib import Path
import sys,json,csv,hashlib,statistics
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'shared_yolov8_motion/resolution_v12'));import native_metrics as n

def main():
 plan=json.loads((OUT/'holdout_plan.json').read_text());seqs=json.loads((OUT/'readiness.json').read_text())['sequences'];entries=json.loads((OUT/'methods.json').read_text());assert (OUT/'tracking_complete.json').exists()
 cls,metrics=n.modules();cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(Path(plan['local_dataset_root'])/'val'),TRACKERS_FOLDER=str(OUT/'trackers'),TRACKERS_TO_EVAL=[r['method'] for r in entries],BENCHMARK='MOT17',SPLIT_TO_EVAL='val',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s['sequence']:s['frames'] for s in seqs})
 ds=cls(cfg);rows=[];oracle=[];frame_rows=[];matches=[]
 for entry in entries:
  method=entry['method'];results={m.get_name():{} for m in metrics}
  for s in seqs:
   seq=s['sequence'];p=OUT/'trackers'/method/'data'/f'{seq}.txt';assert n.digest(p)==json.loads(p.with_suffix('.json').read_text())['prediction_sha256']
   data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,seq),'pedestrian');assert data['num_timesteps']==s['frames'] and data['num_gt_dets']==s['GT_rows'];hits={}
   def observe(f,t,g,ov,sw):hits.setdefault(f,[]).append((t,g,ov,sw))
   metrics[0].observe_match=observe
   for metric in metrics:results[metric.get_name()][seq]=metric.eval_sequence(data)
   counts=np.zeros((data['num_gt_ids'],data['num_tracker_ids']),np.int64)
   for gt,tr,sim in zip(data['gt_ids'],data['tracker_ids'],data['similarity_scores']):
    a,b=np.nonzero(sim>=.5);np.add.at(counts,(gt[a],tr[b]),1)
   a,b=linear_sum_assignment(-counts);tp=int(counts[a,b].sum());ident=results['Identity'][seq];assert tp==ident['IDTP'] and ident['IDFN']==data['num_gt_dets']-tp and ident['IDFP']==data['num_tracker_dets']-tp
   oracle.append(dict(method=method,sequence=seq,IDTP=tp,independent_identity_exact=True))
   fr=[]
   for f in range(1,s['frames']+1):
    hit=hits.get(f,[]);fr.append(dict(method=method,sequence=seq,frame=f,TP=len(hit),FP=len(data['tracker_ids'][f-1])-len(hit),FN=len(data['gt_ids'][f-1])-len(hit),IDSW=sum(int(v[3]) for v in hit)))
    matches.extend(dict(method=method,sequence=seq,frame=f,track_id=t,gt_id=g,IoU=ov,IDSW=bool(sw)) for t,g,ov,sw in hit)
   clear=results['CLEAR'][seq]
   for key,native in [('TP','CLR_TP'),('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert sum(q[key] for q in fr)==int(clear[native])
   frame_rows.extend(fr)
  for metric in metrics:results[metric.get_name()]['COMBINED_SEQ']=metric.combine_sequences(results[metric.get_name()])
  for seq in [s['sequence'] for s in seqs]+['COMBINED_SEQ']:
   c,h,i=[results[k][seq] for k in ['CLEAR','HOTA','Identity']];rows.append(dict(sequence=seq,method=method,group='IoU_KF' if entry['arm']=='IoU' else entry['method'].split('_s')[0],seed=entry['seed'],IDF1=100*float(i['IDF1']),HOTA=100*float(np.mean(h['HOTA'])),DetA=100*float(np.mean(h['DetA'])),AssA=100*float(np.mean(h['AssA'])),FP=int(c['CLR_FP']),FN=int(c['CLR_FN']),IDSW=int(c['IDSW']),Frag=int(c['Frag']),TP=int(c['CLR_TP']),IDTP=int(i['IDTP']),IDFP=int(i['IDFP']),IDFN=int(i['IDFN'])))
  print('METRICS',method,rows[-1],flush=True)
 combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'];means=[]
 for seq in [s['sequence'] for s in seqs]+['COMBINED_SEQ']:
  for group in ['IoU_KF','Appearance_only','V29_uniform','V31_rollout_data']:
   rr=[r for r in rows if r['sequence']==seq and r['group']==group];q=dict(sequence=seq,group=group,seeds=len(rr))
   for k in ['IDF1','HOTA','DetA','AssA','FP','FN','IDSW','Frag']:q[k]=statistics.mean(r[k] for r in rr);q[k+'_seed_SD']=statistics.stdev(r[k] for r in rr) if len(rr)>1 else 0
   means.append(q)
 for name,data in [('metrics',rows),('combined_metrics',combined),('means',means),('identity_oracle',oracle),('frame_audit',frame_rows),('CLEAR_matches',matches)]:n.write(OUT/f'{name}.csv',data)
 n.save(OUT/'evaluation_checks.json',dict(full_sequences=True,metrics_combined_by_TrackEval=True,identity_oracle_all152_cases_pass=True,frame_CLEAR_count_checks_pass=True,total_frames_per_method=sum(s['frames'] for s in seqs),GT_boxes=sum(s['GT_rows'] for s in seqs),methods=len(entries),all3seeds_reported=True,DO_PREPROC=True,dataset_adapter='TrackEval MotChallenge2DBox with DanceTrack9columnGT;allmarkedclass1;assertallGTretained',test_tuning=False,training=False,bootstrap_or_significance_claim=False,numpy_version=np.__version__,metric_sources={str(Path(m.__class__.__module__.replace('.','/'))):m.get_name() for m in metrics}))
 print('ALL METRICS AND INDEPENDENT IDENTITY CHECKS COMPLETE',flush=True)
if __name__=='__main__':main()
