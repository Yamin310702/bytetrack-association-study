"""Locked selection only from training OOF metrics and training GT action labels."""
import common109 as c
import json,csv,pickle
from gate109 import configurations
p=c.verify();assert not (c.OUT/'gate_selection.json').exists();rows=list(csv.DictReader((c.OUT/'tracking/gate_train/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};examples=pickle.load((c.a.OUT/'examples.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in examples};acts=json.loads((c.OUT/'gate_train_actions.json').read_text());key=lambda r:(r['scene'],r['frame'],r['new_ID'],r['old_ID'])
def label(r):
 q=idx[r['scene'],r['frame'],r['new_ID']];j=q['candidate_IDs'].index(r['old_ID']);return q['reasons'][j]
reference=[r for r in acts if r['method']=='V95'];correct={key(r) for r in reference if label(r)=='verified_prior_relink'};wrong=sum(label(r)=='different_person' for r in reference);eligible=[];checks=[]
for name,cfg in configurations(p).items():
 rr=[r for r in acts if r['method']==name];actual={key(r) for r in rr};retained=len(correct&actual);nwrong=sum(label(r)=='different_person' for r in rr);details=[]
 for seq in p['train_scenes']+['COMBINED_SEQ']:
  a=by[seq,name];b=by[seq,'V95'];delta={k:float(a[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};details.append(dict(sequence=seq,delta=delta,metric_pass=delta['FN']<=0 and delta['IDSW']<=0 and delta['IDF1']>=-1e-10))
 passes=all(r['metric_pass'] for r in details) and details[-1]['delta']['IDSW']<0 and retained==len(correct) and nwrong<=wrong
 z=dict(method=name,configuration=cfg,details=details,V95_correct=len(correct),correct_retained=retained,V95_wrong_person=wrong,wrong_person=nwrong,eligible=passes);checks.append(z)
 if passes:
  r=by['COMBINED_SEQ',name];eligible.append((float(r['IDSW']),-float(r['IDF1']),float(r['FN']),cfg['IoU_floor'],-(cfg['scale_bound'] if cfg['scale_bound'] is not None else float('inf')),name))
chosen=min(eligible)[-1] if eligible else None;out=dict(enabled=chosen is not None,method=chosen,configuration=configurations(p)[chosen] if chosen else None,fallback='V95',training_only=True,seed=p['seed'],preserve_all_training_V95_correct_action_keys=True)
c.save(c.OUT/'gate_selection_checks.json',checks);c.save(c.OUT/'gate_selection.json',out);c.save(c.OUT/'gate_selection_lock.json',dict(sha256=c.sha(c.OUT/'gate_selection.json'),metrics_sha256=c.sha(c.OUT/'tracking/gate_train/metrics.csv'),actions_sha256=c.sha(c.OUT/'gate_train_actions.json'),implementation_sha256=c.sha(c.H/'gate109.py'),selection_source_sha256=c.sha(c.H/'select_gate109.py'),before_gate_external=True));print(json.dumps(out,indent=2));c.verify()
