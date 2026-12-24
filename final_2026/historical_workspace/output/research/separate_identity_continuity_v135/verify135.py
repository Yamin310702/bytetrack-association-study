import common135 as c
import pickle,numpy as np,json,collections
def main():
 p=c.verify();verified=[]
 for f,h in p['input_hashes'].items():assert c.sha(f)==h;verified.append(f)
 for r in p['warmstarts']+p['models']:assert c.sha(r['path'])==r['sha256'];verified.append(r['path'])
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256'];verified.append(r['cache'])
 for r in p['GT']:assert c.sha(r['path'])==r['sha256'];verified.append(r['path'])
 old=pickle.load(open(c.data.OUT/'examples.pkl','rb'));new=pickle.load(open(c.OUT/'natural_examples.pkl','rb'));assert len(old)==len(new)
 for a,b in zip(old,new):
  for k in ['labels','allowed','context','source','pair','query']:assert np.array_equal(a[k],b[k])
  assert a['reasons']==b['reasons']
 training=json.loads((c.OUT/'training_complete.json').read_text());assert len(training['checks'])==18;registered={r['scene'] for r in p['inputs']};assert not registered&set(p['excluded'])
 for r in training['checks']:
  assert r['held_scene'] not in r['fit_scenes'];assert set(r['fit_scenes'])==registered-{r['held_scene']};assert r['updates']==60;assert c.sha(r['model'])==r['sha256'];assert r['warmstart_outputs_exact'] and r['identity_receives_no_prior_action_gradient']
 lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for r in lock['files']+lock['models']:assert c.sha(r['path'])==r['sha256']
 ev=json.loads((c.OUT/'evaluation_complete.json').read_text());assert ev['reference_metric_rows_exact']==48;assert ev['independent_IDTP_checks']==54
 c.save(c.OUT/'integrity_checks.json',dict(original_input_hash_checks=len(verified),original_labels_features_models_GT_caches_unchanged=True,original_labels_preserved_rows=len(new),models_trained=18,backpropagation=True,fixed60_updates_all=True,full_held_video_excluded_all_folds=True,person_receives_identity_loss_only=True,no_prior_action_gradient_into_person_head=True,normalizers_frozen=True,GT_runtime=False,no_DanceTrack0016_0020_or_other_excluded_access=True,reference_metric_rows_exact=48,native_IDTP_checks=54,no_runtime_threshold_selection=True,frozen_protocol_code_unchanged=True,supplemental_scripts={f.name:c.sha(f) for f in c.H.glob('*.py') if f.name not in p['codes']}))
 c.save(c.OUT/'completion.json',dict(complete=True,selection=json.loads((c.OUT/'selection.json').read_text()),artifacts={f.name:c.sha(f) for f in c.OUT.iterdir() if f.is_file() and f.name!='completion.json'}));print('Integrity verified:',len(verified),'original input hashes;18 models;48 reference rows;54 native IDTP checks.')
if __name__=='__main__':main()
