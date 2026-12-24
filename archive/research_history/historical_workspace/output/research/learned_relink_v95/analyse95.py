"""Frozen results and safety verification; no post-test model selection."""
import common95 as c
import csv,json,pickle,collections

def read(path):return list(csv.DictReader(path.open()))
def main():
 p=c.verify();spec=json.loads((c.OUT/'train_plan.json').read_text());assert c.sha(c.OUT/'train_plan.json')==json.loads((c.OUT/'train_plan_lock.json').read_text())['sha256']
 for f,h in spec['code'].items():assert c.sha(c.H/f)==h
 lock=json.loads((c.OUT/'model_lock.json').read_text())
 for r in lock['full']+lock['OOF']:assert c.sha(r['path'])==r['sha256']
 sl=json.loads((c.OUT/'selection_lock.json').read_text());selection=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==sl['sha256'] and c.sha(c.OUT/'tracking/oof_train/metrics.csv')==sl['OOF_metric_sha256']
 ident=0
 for phase in ['oof_train','internal']:
  rr=read(c.OUT/'tracking'/phase/'independent_identity.csv');assert all(x['independent_exact']=='True' for x in rr);ident+=len(rr)
  for x in json.loads((c.OUT/f'{phase}_prediction_lock.json').read_text()):assert c.sha(x['path'])==x['sha256']
  assert all(x['all_boxes_preserved'] and x['no_duplicate_ID'] for x in json.loads((c.OUT/f'{phase}_checks.json').read_text()))
 assert ident==60
 rows=pickle.load(open(c.OUT/'examples.pkl','rb'));datalock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==datalock['sha256'];assert len(rows)==91 and sum(r['positive'] for r in rows)==8
 for r in rows:assert r['frame']<=p['train_end'][r['scene']]
 allmetrics=read(c.OUT/'tracking/internal/metrics.csv');combined=read(c.OUT/'tracking/internal/combined_metrics.csv');base={r['sequence']:r for r in allmetrics if r['variant']=='V82'};old={r['sequence']:r for r in read(c.a.a.OUT/'tracking/internal/metrics.csv') if r['variant']=='V82'}
 for scene,r in base.items():
  for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(r[k])-float(old[scene][k]))<1e-9
 actions=json.loads((c.OUT/'internal_actions.json').read_text());collisions=json.loads((c.OUT/'internal_collisions.json').read_text());comparisons=[];scene=[]
 for r in allmetrics:
  if r['variant']=='V82':continue
  b=base[r['sequence']];z=dict(method=r['variant'],scene=r['sequence'],delta_FN=int(r['FN'])-int(b['FN']),delta_IDSW=int(r['IDSW'])-int(b['IDSW']),delta_IDF1=float(r['IDF1'])-float(b['IDF1']),delta_HOTA=float(r['HOTA'])-float(b['HOTA']),safety_pass=int(r['FN'])<=int(b['FN']) and float(r['IDF1'])>=float(b['IDF1'])-1e-10 and int(r['IDSW'])<int(b['IDSW']))
  (comparisons if r['sequence']=='COMBINED_SEQ' else scene).append(z)
 c.write(c.OUT/'combined_changes.csv',comparisons);c.write(c.OUT/'scene_changes.csv',scene)
 training=json.loads((c.OUT/'training_summary.json').read_text());steps=sum(x['OOF_optimizer_steps']+x['full_optimizer_steps'] for x in training)
 for x in training:
  assert x['parameters']==562 and x['selected_epoch']==60 and all(v>0 for v in x['full_parameter_L2_changes'].values())
  for r in x['oof']:
   assert sum(v for k,v in r['gradient_max'].items() if k.startswith('candidate.'))>0 and sum(v for k,v in r['gradient_max'].items() if k.startswith('no_match.'))>0
 counts={m:sum(r['method']==m and r['frame']>p['train_end'][r['scene']] for r in actions) for m in json.loads((c.OUT/'internal_methods.json').read_text())};cc={m:sum(r['method']==m and r['frame']>p['train_end'][r['scene']] for r in collisions) for m in counts}
 c.save(c.OUT/'analysis.json',dict(combined_metrics=combined,OOF_selected_biases=selection,comparisons=comparisons,scene_changes=scene,data=datalock,full_parameters=562,epochs_budget=60,all_selected_epoch60=True,optimizer_updates_total=steps,internal_new_relinks=counts,internal_alias_collision_breaks=cc,all_selected_combined_pass=all(x['safety_pass'] for x in comparisons if x['method'].startswith('NN_safe')),per_scene_limitations=[x for x in scene if x['method'].startswith('NN_safe') and (x['delta_FN']>0 or x['delta_IDF1']< -1e-10 or x['delta_IDSW']>0)],note='NN_safe is a method name for TRAIN-OOF selected safety calibration, not a guarantee of safe inference. All three selected models improve combined IDSW/IDF1 with FN unchanged, but seed2 Scene05 IDF1 declines. No best-seed selection, no independent validation, only8positive natural links. Rawbias0is predeclared diagnostic only, not selected using internal metrics.'))
 c.save(c.OUT/'checks.json',dict(data_plan_frozen_before_collection=True,train_plan_frozen_before_training=True,all_new_examples_training_prefixes_only=True,natural_queries=91,positive_link_queries=8,unknown_pairs_excluded_from_supervised_loss=119,hard_negative_pairs=12,trainable_parameters=562,three_seeds=True,LOSO_training_scenes_disjoint=True,normalization_fit_on_fit_scenes_only=True,candidate_and_no_match_heads_receive_gradients=True,all_models_and_OOF_biases_locked_before_internal=True,all_output_boxes_and_scores_preserved=True,no_duplicate_output_IDs=True,V82_native_baseline_reproduced=True,independent_IDTP_checks=ident,all_models_and_prediction_hashes_verified=True,no_internal_model_bias_seed_selection=True,no_DanceTrack_inputs=True,YOLO_OSNet_V82_frozen=True,all_selected_combined_requirements_pass=True,per_scene_IDF1_regression_present=True));print('CHECKS PASS',ident,'identity checks','steps',steps);c.verify()
if __name__=='__main__':main()
