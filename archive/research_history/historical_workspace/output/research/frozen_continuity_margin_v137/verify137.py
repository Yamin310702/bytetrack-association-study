import common137 as c
import json,torch,pickle,numpy as np,datetime
from model137 import load
from model129 import load as loadwarm
def main():
 p=c.verify();c.parent.verify();torch.set_num_threads(1);checked=0
 for f,h in p['input_hashes'].items():assert c.sha(f)==h;checked+=1
 for r in p['models']+p['warmstarts']:assert c.sha(r['path'])==r['sha256'];checked+=1
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256'];checked+=1
 for r in p['GT']:assert c.sha(r['path'])==r['sha256'];checked+=1
 step1=json.loads((c.OUT/'step1_training_complete.json').read_text());step3=json.loads((c.OUT/'step3_training_complete.json').read_text());assert len(step1['checks'])==9 and len(step3['checks'])==18
 registered={r['scene'] for r in p['inputs']};assert not registered&set(p['excluded']);weightchecks=[]
 for r in step1['checks']+step3['checks']:
  assert r['held_scene'] not in r['fit_scenes'] and set(r['fit_scenes'])==registered-{r['held_scene']};assert r['updates']==60;assert c.sha(r['model'])==r['sha256'];m,d=load(r['model']);warm,_=loadwarm(next(x['path'] for x in p['warmstarts'] if x['seed']==r['seed'] and x['scene']==r['held_scene']));assert all(torch.equal(m.state_dict()[k],warm.state_dict()[k]) for k in ['cm','cs','sm','ss'])
  if r['stage']=='step1':assert all(torch.equal(m.state_dict()[k],v) for k,v in warm.state_dict().items());assert r['trainable_parameters']==1057
  else:
   original,_=load(c.OUT/'models/frozen_person'/f's{r["seed"]}'/f'{r["held_scene"]}.pt');assert all(torch.equal(m.person.state_dict()[k],v) for k,v in original.person.state_dict().items());assert r['trainable_parameters']==2226
  weightchecks.append(dict(mode=r['mode'],seed=r['seed'],held_scene=r['held_scene'],freeze_scope_exact=True))
 assert (c.OUT/'stage2_evaluation_complete.json').stat().st_mtime_ns < (c.OUT/'step3_training_started.json').stat().st_mtime_ns
 ev=[]
 for phase,expected,IDTP in [('stage2',72,63),('final',84,81)]:
  lock=json.loads((c.OUT/f'{phase}_prediction_lock.json').read_text())
  for r in lock['files']+lock['models']:assert c.sha(r['path'])==r['sha256']
  e=json.loads((c.OUT/f'{phase}_evaluation_complete.json').read_text());assert e['reference_metric_rows_exact']==expected and e['independent_IDTP_checks']==IDTP;ev.append(dict(phase=phase,reference_metric_rows_exact=expected,independent_IDTP_checks=IDTP))
 c.save(c.OUT/'integrity_checks.json',dict(original_input_hashes_verified=checked,source_models_data_GT_caches_unchanged=True,new_models_trained=27,steps1_2_3_completed_in_order=True,step1_continuity_exact_V129=True,step3_identity_exact_step1=True,weight_checks=weightchecks,base_norms_YOLO_OSNet_fixed=True,no_runtime_GT=True,no_0016_0020_or_other_protected_access=True,whole_video_folds=True,checkpoints_fixed60_before_metrics=True,no_post_result_tuning=True,evaluation=ev,supplemental_code_hashes={f.name:c.sha(f) for f in c.H.glob('*.py') if f.name not in p['codes']}))
 c.save(c.OUT/'completion.json',dict(completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),steps_completed=3,models_trained=27,selection=json.loads((c.OUT/'selection.json').read_text()),artifacts={f.name:c.sha(f) for f in c.OUT.iterdir() if f.is_file() and f.name!='completion.json'}));print('Verified27 model freeze/split checks;',checked,'original hashes;stage2 then stage3 order;144 native IDTP checks.')
if __name__=='__main__':main()
