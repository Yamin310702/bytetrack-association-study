"""Native metrics plus per-GT global identity-assignment explanations."""
from pathlib import Path
import sys,json,csv,collections
import numpy as np
from scipy.optimize import linear_sum_assignment
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main():
 import importlib.util
 spec=importlib.util.spec_from_file_location('native128',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT;p=json.loads((OUT/'plan.json').read_text());lock=json.loads((OUT/'prediction_lock.json').read_text())
 for r in lock['files']:assert n.digest(Path(r['path']))==r['sha256']
 assert not (OUT/'evaluation_complete.json').exists();n.save(OUT/'evaluation_started.json',dict(predictions_locked_before_GT=True));seq=p['scene'];split={seq:dict(validation_frames=p['frames'],first_original_frame=1)};n.LAYOUT={'splits':{'audit':split}};cls,metrics=n.modules()
 def dataset(cls,root,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'extra_IDSW_audit_v94/results/evaluation_GT/train'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset;methods=json.loads((OUT/'methods.json').read_text());n.evaluate_tracking('audit',methods,cls,metrics)
 rows=list(csv.DictReader(open(OUT/'tracking/audit/metrics.csv')));old=list(csv.DictReader(open(ROOT/'long_gap_finetune_v127/results/tracking/train/metrics.csv')));exact=0
 for task in p['tasks']:
  if not task['control']:continue
  a=next(r for r in rows if r['variant']==task['method'] and r['sequence']==seq);b=next(r for r in old if r['variant']==task['method'] and r['sequence']==seq)
  for k in a:
   if k not in ['variant','sequence']:assert float(a[k])==float(b[k]),(task['method'],k)
  exact+=1
 # An independent maximum-overlap identity assignment, not frame-wise CLEAR matches.
 ds=dataset(cls,OUT/'tracking/audit/MOT17/trackers',split,methods);assignments=[];pairrows=[]
 for method in methods:
  d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,seq),'pedestrian');counts=np.zeros((d['num_gt_ids'],d['num_tracker_ids']),np.int64);gm={};tm={};frames=collections.defaultdict(list)
  for f,(gg,tt,sim,og,ot) in enumerate(zip(d['gt_ids'],d['tracker_ids'],d['similarity_scores'],d['original_gt_ids'],d['original_tracker_ids']),1):
   gm.update(zip(gg,og));tm.update(zip(tt,ot));a,b=np.nonzero(sim>=.5);np.add.at(counts,(gg[a],tt[b]),1)
   for i,j in zip(a,b):frames[int(gg[i]),int(tt[j])].append(f)
  a,b=linear_sum_assignment(-counts);assert int(counts[a,b].sum())==int(next(r['IDTP'] for r in rows if r['variant']==method and r['sequence']==seq));allocation=dict(zip(a,b))
  for gi in range(d['num_gt_ids']):
   ti=allocation.get(gi);assignments.append(dict(method=method,GT_ID=int(gm[gi]),assigned_track=int(tm[ti]) if ti is not None else None,IDTP=int(counts[gi,ti]) if ti is not None else 0))
   for tj in np.flatnonzero(counts[gi]):pairrows.append(dict(method=method,GT_ID=int(gm[gi]),track_ID=int(tm[tj]),overlap_frames=int(counts[gi,tj]),first_frame=min(frames[gi,tj]),last_frame=max(frames[gi,tj])))
 n.write(OUT/'identity_assignments.csv',assignments);n.write(OUT/'identity_overlap_counts.csv',pairrows);n.save(OUT/'evaluation_complete.json',dict(native_control_rows_exact=exact,native_identity_consistency_checks=len(methods),extra_per_GT_assignment_checks=len(methods),native_full_sequence_metrics=True))
if __name__=='__main__':main()
