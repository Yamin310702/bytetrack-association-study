from boot import c,OUT,OLD,NEW
import json,csv,numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();n=c.module('v70_diagnostic_metrics',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,metrics=n.modules();cases=json.loads((OUT/'diagnostic_plan.json').read_text())['cases'];rows=[];allhits=[];extras=read(OUT/'additional_switches.csv');original=read(c.OUT/'tracking/validation_development_half/metrics.csv')
 for index,case in enumerate(cases):
  seq=case['sequence'];name=case['case'];info=next(r['info'] for r in p['inputs'] if r['seed']==case['seed'] and r['sequence']==seq);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(OUT/'diagnostic_tracking'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:info['validation_frames']});ds=cls(cfg);data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian');hits=[]
  def observe(f,t,g,ov,sw):hits.append(dict(case=name,seed=case['seed'],sequence=seq,frame=f,original_frame=f+info['first_original_frame']-1,track_id=t,GT=g,IoU=ov,IDSW=sw))
  metrics[0].observe_match=observe;cl,ho,ide=[m.eval_sequence(data) for m in metrics];switches={(r['frame'],r['GT']) for r in hits if r['IDSW']};base=next(r for r in original if r['sequence']==seq and r['variant']==f"{NEW}_s{case['seed']}");avoided=[r for r in extras if int(r['seed'])==case['seed'] and r['sequence']==seq and (int(r['frame']),int(r['GT'])) not in switches]
  row=dict(**case,IDSW=int(cl['IDSW']),IDF1=100*float(ide['IDF1']),HOTA=100*float(np.mean(ho['HOTA'])),FN=int(cl['CLR_FN']),FP=int(cl['CLR_FP']),Frag=int(cl['Frag']),original_extra_events_absent=len(avoided),absent_original_extra_events=json.dumps([(r['original_frame'],r['GT']) for r in avoided]))
  for k in ['IDSW','IDF1','HOTA','FN','FP','Frag']:row[k+'_delta']=row[k]-float(base[k])
  rows.append(row);allhits.extend(hits)
  if (index+1)%10==0:print('EVALUATED',index+1,'/',len(cases),flush=True)
 c.write(OUT/'diagnostic_metrics.csv',rows);c.write(OUT/'diagnostic_CLEAR_matches.csv',allhits);print('ALL DIAGNOSTICS EVALUATED',len(rows),flush=True)
if __name__=='__main__':main()
