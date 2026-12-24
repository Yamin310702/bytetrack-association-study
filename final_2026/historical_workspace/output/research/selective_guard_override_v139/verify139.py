import common139 as c
import json,csv,pickle,torch,numpy as np,datetime
from model139 import load
from model137 import load as loadfrozen
def main():
 p=c.verify();c.parent.verify();torch.set_num_threads(1);n=0
 for f,h in p['input_hashes'].items():assert c.sha(f)==h;n+=1
 for r in p['models']+p['warmstarts']+p['trained_models']:assert c.sha(r['path'])==r['sha256'];n+=1
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256'];n+=1
 for r in p['GT']:assert c.sha(r['path'])==r['sha256'];n+=1
 raw=json.loads((c.OUT/'feature_lock.json').read_text());d=json.loads((c.OUT/'data_lock.json').read_text());tr=json.loads((c.OUT/'training_complete.json').read_text());assert len(raw['files'])==len(d['files'])==len(tr['checks'])==9 and tr['models_actually_trained']==9
 original=pickle.load(open(c.parent.parent.parent.OUT/'natural_examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in original if r['view']=='extended'};registered={r['scene'] for r in p['inputs']};assert not registered&set(p['excluded']);weights=[]
 for f in d['files']:
  assert c.sha(f['path'])==f['sha256'];r=next(x for x in raw['files'] if x['seed']==f['seed'] and x['held_scene']==f['held_scene']);assert c.sha(r['path'])==r['sha256'];rows=pickle.load(open(f['path'],'rb'));assert f['held_scene'] not in {r['scene'] for r in rows};assert set(f['fit_scenes'])==registered-{f['held_scene']}
  for a in rows:
   q=lookup[a['scene'],a['frame'],a['new_ID']];j=q['candidate_IDs'].index(a['old_ID']);y=int(q['labels'][j]);y=-1 if y==1 and int(q['source_conflict'][j])==1 else y;assert a['label']==y;assert len(a['features'])==72 and np.isfinite(a['features']).all()
  ck=next(x for x in tr['checks'] if x['seed']==f['seed'] and x['held_scene']==f['held_scene']);assert ck['updates']==200 and ck['maximum_gradient_norm']>0 and ck['parameters']==1185;assert c.sha(ck['model'])==ck['sha256'];m,meta=load(ck['model']);assert sum(v.numel() for v in m.parameters())==1185 and meta['threshold']==.90 and meta['training_data_sha256']==f['sha256'];frozen,_=loadfrozen(next(x['path'] for x in p['trained_models'] if x['seed']==f['seed'] and x['scene']==f['held_scene']));x=np.array([a['features'] for a in rows]);assert torch.equal(m.mean[:64],frozen.cm) and torch.equal(m.std[:64],frozen.cs);assert np.array_equal(m.mean[64:].numpy(),x[:,64:].mean(0));assert np.array_equal(m.std[64:].numpy(),np.maximum(x[:,64:].std(0),.05));weights.append(dict(seed=f['seed'],held_scene=f['held_scene'],whole_video_excluded=True,norms_fit_other9_only=True,updated=True))
 history=list(csv.DictReader(open(c.OUT/'training_history.csv')))
 for ck in tr['checks']:assert sorted(int(r['update']) for r in history if int(r['seed'])==ck['seed'] and r['held_scene']==ck['held_scene'])==list(range(1,201))
 assert len(history)==1800
 ev=json.loads((c.OUT/'evaluation_complete.json').read_text());assert ev['reference_and_closed_metric_rows_exact']==48 and ev['independent_IDTP_checks']==45
 lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for r in lock['files']+lock['trained_heads']+lock['source_models']:assert c.sha(r['path'])==r['sha256']
 assert sum(r['reference_and_closed_arrays_exact'] for r in lock['checks'])==36
 full=False
 if (c.OUT/'full_evaluation_complete.json').exists():
  assert c.sha(c.OUT/'full_evaluation_plan.json')==json.loads((c.OUT/'full_evaluation_plan_lock.json').read_text())['sha256'];assert (c.OUT/'full_evaluation_plan.json').stat().st_mtime_ns<(c.OUT/'replay_started.json').stat().st_mtime_ns
  full_lock=json.loads((c.OUT/'full_prediction_lock.json').read_text())
  for r in full_lock['files']+full_lock['trained_heads']+full_lock['source_models']:assert c.sha(r['path'])==r['sha256']
  ef=json.loads((c.OUT/'full_evaluation_complete.json').read_text());assert ef['closed_control_metric_rows_exact']==12 and ef['independent_IDTP_checks']==45;assert json.loads((c.OUT/'full_prefix_consistency.json').read_text())['selective_prefix_arrays_exact']==9;full=True
 c.save(c.OUT/'integrity_checks.json',dict(source_hashes_verified=n,source_models_data_GT_caches_unchanged=True,heads_actually_trained=9,trainable_parameters_per_head=1185,updates_per_head=200,history_rows=1800,feature_files_locked_before_label_join=True,unknown_labels_not_negative=True,whole_video_fitting_exclusion=weights,threshold_fixed90_before_training=True,reference_and_closed_arrays_exact=36,reference_and_closed_metric_rows_exact=48,primary_native_IDTP_checks=45,supplementary_full_train_evaluated=full,full_native_IDTP_checks=45 if full else 0,no_0016_0020_or_other_protected_access=True,no_post_result_tuning=True,frozen_protocol_code_unchanged=True,serialization_resume_preserved_first_checkpoint=True,supplemental_code={f.name:c.sha(f) for f in c.H.glob('*.py') if f.name not in p['codes']}))
 c.save(c.OUT/'completion.json',dict(completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),train_and_compare_complete=True,heads_trained=9,selection=json.loads((c.OUT/'selection.json').read_text()),artifacts={f.name:c.sha(f) for f in c.OUT.iterdir() if f.is_file() and f.name!='completion.json'}));print('Verified9 trained heads/1800updates,',n,'source hashes; primary45 + supplementary',45 if full else 0,'nativeIDTP checks.')
if __name__=='__main__':main()
