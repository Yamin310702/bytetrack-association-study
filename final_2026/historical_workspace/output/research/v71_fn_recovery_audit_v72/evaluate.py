from boot import c,OUT,METHOD
import json,csv,collections,numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();n=c.module('v72_recovery_evaluator',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,metrics=n.modules();cases=json.loads((OUT/'candidate_plan.json').read_text())['cases'];basehits=read(c.OUT/'tracking/validation_development_half/CLEAR_matches.csv');basemetrics=read(c.OUT/'tracking/validation_development_half/metrics.csv');basecounts=collections.Counter((r['variant'],r['sequence'],int(r['gt_id'])) for r in basehits if r['IDSW']=='True');rows=[];targethits=[]
 for seed in p['seeds']:
  for seq in p['comparison_scenes']:cases.append(dict(case=f'control_s{seed}_{seq}',seed=seed,sequence=seq,frame=None))
 for index,case in enumerate(cases):
  seq=case['sequence'];name=case['case'];entry=next(e for e in p['inputs'] if e['seed']==case['seed'] and e['sequence']==seq);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(OUT/'diagnostic_tracking'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:entry['info']['validation_frames']});ds=cls(cfg);d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian');hits=[]
  def observe(f,t,g,ov,sw):hits.append(dict(frame=f,track_id=t,GT=g,IDSW=sw,IoU=ov))
  metrics[0].observe_match=observe;cl,ho,ide=[m.eval_sequence(d) for m in metrics];reference=f"{METHOD}_s{case['seed']}";base=next(r for r in basemetrics if r['variant']==reference and r['sequence']==seq);sw=collections.Counter(r['GT'] for r in hits if r['IDSW']);worseGT=[g for g,count in sw.items() if count>basecounts[(reference,seq,g)]];row=dict(**case,IDSW=int(cl['IDSW']),IDF1=100*float(ide['IDF1']),HOTA=100*float(np.mean(ho['HOTA'])),FN=int(cl['CLR_FN']),FP=int(cl['CLR_FP']),Frag=int(cl['Frag']),GTs_with_more_IDSW=json.dumps(worseGT))
  for k in ['IDSW','IDF1','HOTA','FN','FP','Frag']:row[k+'_delta']=row[k]-float(base[k])
  current=next((r for r in hits if r['frame']==case['frame'] and r['GT']==case.get('GT')),None);targetcorrect=bool(current and current['track_id']==case['track_id']) if case['frame'] else None
  row['target_recovered_with_requested_ID']=targetcorrect;row['requested_goal']=bool(targetcorrect and row['FN_delta']<0 and row['IDSW_delta']<=0);row['strict_identity_goal']=bool(row['requested_goal'] and not worseGT and row['IDF1_delta']>=-1e-9 and row['HOTA_delta']>=-1e-9);row['full_quality_goal']=bool(row['strict_identity_goal'] and row['FP_delta']<=0 and row['Frag_delta']<=0);rows.append(row)
  if current:targethits.append(dict(case=name,**current))
  if (index+1)%20==0:print('EVALUATED',index+1,'/',len(cases),flush=True)
 c.write(OUT/'diagnostic_metrics.csv',rows);c.write(OUT/'recovered_target_matches.csv',targethits);c.write(OUT/'recoverable_requested_goal.csv',[r for r in rows if r['frame'] and r['requested_goal']]);c.write(OUT/'recoverable_full_quality.csv',[r for r in rows if r['frame'] and r['full_quality_goal']]);print('EVALUATION COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
