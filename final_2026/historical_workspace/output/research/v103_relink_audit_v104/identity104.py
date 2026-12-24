"""Exact native ID-count matrices; all IDs are model-specific, ties may differ."""
from pathlib import Path
import json,importlib.util,csv
import numpy as np
from scipy.optimize import linear_sum_assignment
H=Path(__file__).resolve().parent;O=H/'results';plan=json.loads((O/'plan.json').read_text());spec=importlib.util.spec_from_file_location('identity_native104',H.parent/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);cls,metrics=n.modules();gt=Path(json.loads((H.parent/'frozen_validation_v96/results/plan.json').read_text())['data_root'])/'train';out=[]
for t in plan['targets']:
 phase=t['phase'];seq=t['sequence'];layout=json.loads((O/f'{phase}_layout.json').read_text());methods=['V95','V103']+(['drop_f266_n21'] if seq=='dancetrack0027' else ['restore_f438_n38','drop_f615_n56']);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(O/f'tracking/{phase}/MOT17/trackers'),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=False,PRINT_CONFIG=False,SEQ_INFO={seq:layout[seq]['validation_frames']});ds=cls(cfg);native={r['variant']:r for r in csv.DictReader((O/f'tracking/{phase}/metrics.csv').open()) if r['sequence']==seq}
 for method in methods:
  d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,seq),'pedestrian');counts=np.zeros((d['num_gt_ids'],d['num_tracker_ids']),np.int64);gm={};tm={};frames={}
  for f,(gg,tt,oo,ot,sim) in enumerate(zip(d['gt_ids'],d['tracker_ids'],d['original_gt_ids'],d['original_tracker_ids'],d['similarity_scores']),1):
   gm.update({int(a):int(b) for a,b in zip(gg,oo)});tm.update({int(a):int(b) for a,b in zip(tt,ot)});a,b=np.nonzero(sim>=.5);np.add.at(counts,(gg[a],tt[b]),1)
   for i,j in zip(a,b):frames.setdefault((int(gg[i]),int(tt[j])),[]).append(f)
  a,b=linear_sum_assignment(-counts);tp=int(counts[a,b].sum());assert tp==int(native[method]['IDTP']);win=dict(zip(a,b));assignments=[]
  for i in range(d['num_gt_ids']):
   best=sorted([(int(counts[i,j]),tm[j]) for j in range(d['num_tracker_ids']) if counts[i,j]],reverse=True);j=win.get(i);assignments.append(dict(GT=gm[i],assigned_track=tm[j] if j is not None else None,IDTP=int(counts[i,j]) if j is not None else 0,top_candidates=[dict(track=tid,potential_matches=count) for count,tid in best]))
  pairs=[dict(GT=gm[i],track=tm[j],potential_matches=int(counts[i,j]),frames=ff) for (i,j),ff in frames.items()];out.append(dict(phase=phase,method=method,IDTP=tp,GT_detections=d['num_gt_dets'],tracker_detections=d['num_tracker_dets'],assignments=assignments,all_pairs=pairs))
(O/'global_identity_evidence.json').write_text(json.dumps(out,indent=2));print('Exact global identity evidence saved',len(out),'control/intervention matrices')
