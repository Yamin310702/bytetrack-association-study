import boot
from boot import c,OUT
import json,numpy as np
from scipy.optimize import linear_sum_assignment
def main():
 plan=json.loads((OUT/'intervention_plan.json').read_text());n=c.module('v68_intervention_eval',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,metrics=n.modules();rows=[];GTrows=[];hits=[]
 for seq,arms in plan['cases'].items():
  for name in arms:
   cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.DATA/'train'),TRACKERS_FOLDER=str(OUT/'diagnostic_tracking'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:1203});ds=cls(cfg);d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian')
   def observe(f,t,g,ov,sw):hits.append(dict(sequence=seq,arm=name,frame=f,track_id=t,GT=g,IoU=ov,IDSW=sw))
   metrics[0].observe_match=observe
   cl,ho,ide=[m.eval_sequence(d) for m in metrics]
   cnt=np.zeros((d['num_gt_ids'],d['num_tracker_ids']),np.int64);gm={int(r):int(o) for rr,oo in zip(d['gt_ids'],d['original_gt_ids']) for r,o in zip(rr,oo)};tm={int(r):int(o) for rr,oo in zip(d['tracker_ids'],d['original_tracker_ids']) for r,o in zip(rr,oo)}
   for g,t,sim in zip(d['gt_ids'],d['tracker_ids'],d['similarity_scores']):a,b=np.nonzero(sim>=.5);np.add.at(cnt,(g[a],t[b]),1)
   a,b=linear_sum_assignment(-cnt);assert int(cnt[a,b].sum())==int(ide['IDTP'])
   for i,j in zip(a,b):GTrows.append(dict(sequence=seq,arm=name,GT=gm[i],track=tm[j],IDTP=int(cnt[i,j])))
   rows.append(dict(sequence=seq,arm=name,IDF1=100*ide['IDF1'],HOTA=100*np.mean(ho['HOTA']),IDTP=int(ide['IDTP']),FN=int(cl['CLR_FN']),FP=int(cl['CLR_FP']),IDSW=int(cl['IDSW']),Frag=int(cl['Frag'])))
 c.write(OUT/'diagnostic_metrics.csv',rows);c.write(OUT/'diagnostic_GT_IDTP.csv',GTrows);c.write(OUT/'diagnostic_CLEAR_matches.csv',hits);print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
