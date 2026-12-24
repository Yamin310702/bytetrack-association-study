from boot import *
import numpy as np
def main():
 p=c.verify();plan=json.loads((OUT/'plan.json').read_text());n=c.module('v75_native',ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,metrics=n.modules();allhits=[];rows=[]
 for case in plan['cases']:
  name=case['case'];seq=case['sequence'];info=next(r['info'] for r in p['inputs'] if r['seed']==SEED and r['sequence']==seq)
  path=OUT/'tracking'/name/'data'/f'{seq}.txt';assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(OUT/'tracking'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:info['validation_frames']});ds=cls(cfg);data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian');hits=[]
  def observe(f,t,g,ov,sw):hits.append(dict(case=name,sequence=seq,frame=f,original_frame=f+info['first_original_frame']-1,track_id=t,GT=g,IoU=ov,IDSW=sw))
  metrics[0].observe_match=observe;cl,ho,ide=[m.eval_sequence(data) for m in metrics];allhits.extend(hits)
  rows.append(dict(**case,IDSW=int(cl['IDSW']),FN=int(cl['CLR_FN']),FP=int(cl['CLR_FP']),Frag=int(cl['Frag']),IDF1=100*float(ide['IDF1']),HOTA=100*float(np.mean(ho['HOTA'])),IDTP=int(ide['IDTP']),IDFP=int(ide['IDFP']),IDFN=int(ide['IDFN'])))
  assert sum(r['IDSW'] for r in hits)==cl['IDSW'];print('EVALUATED',name,rows[-1],flush=True)
 c.write(OUT/'metrics.csv',rows);c.write(OUT/'CLEAR_matches.csv',allhits)
 for seq in {r['sequence'] for r in rows}:
  for arm in ['V71','V74']:
   r=next(r for r in rows if r['sequence']==seq and r['arm']==arm);native=next(x for x in read(c.OUT/'tracking/validation_development_half/metrics.csv') if x['sequence']==seq and x['variant']==('V71' if arm=='V71' else 'anti_handoff')+f'_s{SEED}')
   for k in ['IDSW','FN','FP','Frag','IDF1','HOTA','IDTP','IDFP','IDFN']:assert abs(float(native[k])-r[k])<1e-9
 c.save(OUT/'evaluation_checks.json',dict(original_metrics_exact=True,CLEAR_event_counts_exact=True,no_V67_access=True,no_training=True))
if __name__=='__main__':main()
