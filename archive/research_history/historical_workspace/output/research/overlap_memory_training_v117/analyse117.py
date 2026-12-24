"""Read-only post-evaluation diagnostics, never used to change training settings."""
import common117 as c
import csv,json,pickle,collections,numpy as np
p=c.verify();assert(c.OUT/'decision.json').exists();rr=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));aa=json.loads((c.OUT/'train_actions.json').read_text());labels={(r['scene'],r['frame'],r['new_ID']):r for r in pickle.load((c.OUT/'natural.pkl').open('rb'))};new=pickle.load((c.OUT/'new_views.pkl').open('rb'));summ=json.loads((c.OUT/'training_summary.json').read_text());models=json.loads((c.OUT/'model_lock.json').read_text());assert len(models['files'])==12 and all(c.sha(r['path'])==r['sha256'] for r in models['files']);checks=json.loads((c.OUT/'train_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in checks['files']);changes=[];pres=[]
def key(a):return a['scene'],a['frame'],a['new_ID'],a['old_ID']
def evidence(k):
 r=labels[k[:3]];j=r['candidate_IDs'].index(k[3]);return dict(scene=k[0],frame=k[1],new_ID=k[2],old_ID=k[3],safe_prior_label=int(r['labels'][j]),memory_ready=bool((r['memory'][j]>=0).any()),target_GT=int(r['target_GT']))
for seed in p['seeds']:
 method=f'trained_overlap_read_s{seed}';keys={key(a) for a in aa if a['method']==method}
 for ref in [f'V95_s{seed}',f'original_memory_s{seed}',f'unretrained_overlap_read_s{seed}']:
  base={key(a) for a in aa if a['method']==ref};correct={k for k in base if evidence(k)['safe_prior_label']==1};changes.append(dict(seed=seed,method=method,reference=ref,added=[evidence(k) for k in sorted(keys-base)],removed=[evidence(k) for k in sorted(base-keys)]));pres.append(dict(seed=seed,reference=ref,verified_correct=len(correct),preserved=len(correct&keys),missing=[evidence(k) for k in sorted(correct-keys)]))
matches=list(csv.DictReader((c.OUT/'tracking/train/CLEAR_matches.csv').open()));switch=[]
for seed in p['seeds']:
 for ref in [f'V95_s{seed}',f'unretrained_overlap_read_s{seed}']:
  method=f'trained_overlap_read_s{seed}';b={(r['sequence'],r['frame'],r['gt_id']):r for r in matches if r['variant']==ref};n={(r['sequence'],r['frame'],r['gt_id']):r for r in matches if r['variant']==method}
  for k in sorted(set(b)|set(n)):
   bs=k in b and b[k]['IDSW']=='True';ns=k in n and n[k]['IDSW']=='True'
   if bs!=ns:switch.append(dict(seed=seed,reference=ref,scene=k[0],frame=int(k[1]),GT=int(k[2]),reference_ID=int(b[k]['track_id']) if k in b else None,new_ID=int(n[k]['track_id']) if k in n else None,reference_switch=bs,new_switch=ns))
steps=0
for s in summ:
 for fold in s['folds']:
  e=fold['fit_examples'];steps+=30*max(int(np.ceil(e['natural']/16)),int(np.ceil(e['auxiliary']/128)))
 steps+=s['optimizer_steps']
c.save(c.OUT/'action_changes.json',changes);c.save(c.OUT/'correct_action_preservation.json',pres);c.write(c.OUT/'switch_changes.csv',switch);c.save(c.OUT/'analysis.json',dict(training=summ,actual_optimizer_steps=steps,checkpoints=12,trainable_parameters_each=22500,new_auxiliary_distinct_scene_GT_keys=len({(r['scene'],r['target_GT']) for r in new}),new_auxiliary_distinct_targets=len({(r['scene'],r['frame'],int(r['current'][-1])) for r in new}),new_groups=len(new),new_groups_are_not_independent_people=True,actions=changes,preservation=pres,switch_changes=switch,combined=[r for r in rr if r['sequence']=='COMBINED_SEQ'],decision=json.loads((c.OUT/'decision.json').read_text()),checks=dict(zero_arrays_exact=sum(x['zero_strength'] for x in checks['checks']),archived_control_arrays_exact=sum(not x['zero_strength'] for x in checks['checks']),input_construction_queries_exact=checks['input_construction_queries_exact'],weights_buffers_unchanged=checks['weights_buffers_unchanged'],all_prediction_hashes_verified=True)));print(json.dumps(dict(steps=steps,checkpoints=12,selected_epochs=[r['selected_epoch'] for r in summ],decision=json.loads((c.OUT/'decision.json').read_text())),indent=2))
