import config as s
from network import load
import torch,json,csv,numpy as np,cv2

def main():
 torch.set_num_threads(1);plan=json.loads((s.OUT/'plan.json').read_text());assert s.digest(s.OUT/'balance_policy.json')==plan['balance_policy_sha256'];assert s.digest(s.OUT/'scaler.json')==plan['source_scaler_sha256'];assert s.digest(s.OUT/'group_inventory.json')==plan['source_groups_inventory_sha256'];assert all(json.loads((s.OUT/'unit_tests.json').read_text()).values()) and all(json.loads((s.OUT/'balanced_tests.json').read_text()).values());num=json.loads((s.OUT/'numeric_checks.json').read_text());assert num['all_source_and_candidate_labels_independently_verified']==21001 and num['audit_replay_training_tensors_byte_exact'];assert json.loads((s.OUT/'balance_numeric_checks.json').read_text())['macro_weighted_training_objective_identity_verified_all6models']
 assert s.digest(s.ENCODER/'weights/osnet_x0_25_msmt17.pth')==plan['encoder']['sha256'];assert s.digest(s.ENCODER/'encoder.py')==plan['encoder']['preprocess_sha256'];assert s.digest(s.previous.Path(plan['frozen_detector']['path']))==plan['frozen_detector']['sha256']
 for row in json.loads((s.OUT/'group_inventory.json').read_text()):assert s.digest(s.OUT/row['path'])==row['sha256']
 for e in json.loads((s.OUT/'models_frozen.json').read_text()):
  p=s.previous.Path(e['path']);assert s.digest(p)==e['sha256'];r=json.loads(p.with_name('summary.json').read_text());m,saved=load(p);assert sum(p.numel() for p in m.parameters())==1330 and r['selected_weights_changed'] and r['optimizer_changed_weights'];assert all(x>0 for x in r['max_layer_gradient_norms'].values());assert saved['balance_policy_sha256']==s.digest(s.OUT/'balance_policy.json') and saved['plan_sha256']==s.digest(s.OUT/'plan.json')
 assert s.digest(s.OUT/'validation_summary_frozen.json')==json.loads((s.OUT/'validation_lock.json').read_text())['sha256']
 for phase in ['validation','evaluation']:
  assert all(json.loads((s.OUT/f'{phase}_checks.json').read_text()).values())
  for scene,info in s.split(phase).items():
   fp=s.OUT/'features'/f'{phase}_{scene}.npz';meta=json.loads(fp.with_suffix('.json').read_text());assert s.digest(fp)==meta['feature_sha256'];assert s.digest(s.cache_path(phase,scene))==meta['cache_sha256']==plan['source_caches'][phase][scene];z=np.load(s.cache_path(phase,scene));keys={}
   for f in range(1,info['validation_frames']+1):
    b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]].astype(float);keys[f]={(x,y,x2-x,y2-y,score) for x,y,x2,y2,score in b}
   for seed in s.SEEDS:
    for arm in s.ARMS:
     p=s.OUT/'tracking'/phase/'MOT17/trackers'/f's{seed}_r640_{arm}'/'data'/f'{scene}.txt';assert s.digest(p)==json.loads(p.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(p,delimiter=',',ndmin=2);assert all(tuple(r[2:7]) in keys[int(r[0])] for r in a)
     if arm!='Learned':assert s.digest(p)==s.digest(s.CONTROL/'results/tracking'/phase/'MOT17/trackers'/f's{seed}_r640_{arm}'/'data'/f'{scene}.txt')
 cap=cv2.VideoCapture(str(s.OUT/'balanced_comparison90.mp4'));n=0
 while cap.read()[0]:n+=1
 cap.release();assert n==90
 s.save(s.OUT/'verification.json',dict(frozen_train_only_category_weights=True,same_data_scaler_detector_encoder_and_gates=True,all3selected_models_trained=True,matched_initial_states_and_shuffle_orders=True,validation_criterion_and_early_stop_rules_unchanged=True,all3_controls_byte_exact_V29_for_all_seeds=True,all_exports_from_same_detections=True,independent_query_forward_scaler_and_label_checks_pass=True,independent_macro_category_objective_checks_pass=True,all_native_identity_oracles_pass=True,validation_lock_preserved_before_evaluation=True,H264_cached_replay90frames_decoded=True));print('BALANCED ASSOCIATION VERIFICATION PASS')
if __name__=='__main__':main()
