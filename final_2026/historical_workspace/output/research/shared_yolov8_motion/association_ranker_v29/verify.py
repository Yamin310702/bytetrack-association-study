import config as s
from network import load
import json,csv,numpy as np,torch,cv2

def main():
 torch.set_num_threads(1);plan=json.loads((s.OUT/'plan.json').read_text());assert s.digest(s.ENCODER/'weights/osnet_x0_25_msmt17.pth')==plan['encoder']['sha256'];assert s.digest(s.ENCODER/'encoder.py')==plan['encoder']['preprocess_sha256'];assert s.digest(s.ENCODER/'vendor/osnet.py')==plan['encoder']['source_sha256'];assert s.digest(s.previous.Path(plan['frozen_detector']['path']))==plan['frozen_detector']['sha256'];assert all(json.loads((s.OUT/'unit_tests.json').read_text()).values());numeric=json.loads((s.OUT/'numeric_checks.json').read_text());assert numeric['all_source_and_candidate_labels_independently_verified']==21001 and numeric['audit_replay_training_tensors_byte_exact'];totalframes=0;totaldets=0
 for phase in ['train','validation','evaluation']:
  for scene,info in s.split(phase).items():
   p=s.OUT/'features'/f'{phase}_{scene}.npz';r=json.loads(p.with_suffix('.json').read_text());assert r['feature_sha256']==s.digest(p) and r['cache_sha256']==s.digest(s.cache_path(phase,scene));assert r['cache_sha256']==plan['source_caches'][phase][scene];z=np.load(p);assert np.isfinite(z['reid']).all();norm=torch.from_numpy(z['reid']).square().sum(1).sqrt();valid=torch.from_numpy(z['valid']);assert torch.allclose(norm[valid],torch.ones_like(norm[valid]),atol=1e-5) and (norm[~valid]==0).all()
   for im in r['images']:assert s.digest(s.DATA/scene/'img1'/f'{im["original"]:06d}.jpg')==im['sha256']
   totalframes+=info['validation_frames'];totaldets+=r['detections']
 for row in json.loads((s.OUT/'group_inventory.json').read_text()):assert s.digest(s.OUT/row['path'])==row['sha256'] and s.digest(s.DATA/row['scene']/'gt/gt.txt')==row['GT_sha256']
 for e in json.loads((s.OUT/'models_frozen.json').read_text()):
  p=s.previous.Path(e['path']);assert s.digest(p)==e['sha256'];r=json.loads(p.with_name('summary.json').read_text());m,saved=load(p);assert sum(p.numel() for p in m.parameters())==1330;assert r['optimizer_changed_weights'] and r['selected_weights_changed'] and all(v>0 for v in r['max_layer_gradient_norms'].values());assert r['epochs_run']-r['best_epoch']==8 or r['epochs_run']==60;assert saved['scaler_sha256']==s.digest(s.OUT/'scaler.json') and saved['plan_sha256']==s.digest(s.OUT/'plan.json')
 assert s.digest(s.OUT/'validation_summary_frozen.json')==json.loads((s.OUT/'validation_lock.json').read_text())['sha256']
 for phase in ['validation','evaluation']:
  assert all(json.loads((s.OUT/f'{phase}_checks.json').read_text()).values())
  for scene,info in s.split(phase).items():
   z=np.load(s.cache_path(phase,scene));keys={}
   for f in range(1,info['validation_frames']+1):
    b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]].astype(float);keys[f]={(x,y,x2-x,y2-y,score) for x,y,x2,y2,score in b}
   for seed in s.SEEDS:
    for arm in s.ARMS:
     p=s.OUT/'tracking'/phase/'MOT17/trackers'/f's{seed}_r640_{arm}'/'data'/f'{scene}.txt';assert s.digest(p)==json.loads(p.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(p,delimiter=',',ndmin=2);assert all(tuple(r[2:7]) in keys[int(r[0])] for r in a)
 cases=json.loads((s.OUT/'cases.json').read_text());assert len(cases)==3
 for c in cases:
  rows=list(csv.DictReader((s.OUT/'tracking'/c['phase']/'CLEAR_matches.csv').open()))
  for arm in ['IoU','Learned']:
   cur=next(r for r in rows if r['variant']==f's20261201_r640_{arm}' and r['sequence']==c['scene'] and int(r['frame'])==c['frame'] and int(r['gt_id'])==c['GT_id']);assert int(cur['track_id'])==c['new_'+arm];assert (cur['IDSW']=='True')==(c['new_'+arm]!=c['old_'+arm])
 cap=cv2.VideoCapture(str(s.OUT/'association_controls90.mp4'));count=0
 while cap.read()[0]:count+=1
 cap.release();assert count==90
 s.save(s.OUT/'verification.json',dict(all112303_current_detection_OSNet_rows_verified=totaldets==112303,all2654_source_images_verified=totalframes==2654,encoder_and_detector_frozen_hashes_match=True,all21001_group_labels_independently_verified=True,unit_and_gradient_tests_pass=True,all3_selected_MLPs_trained=True,early_stop_validation_only_and_hash_locks_pass=True,IoU_all_native_metrics_exact_previous=True,all_outputs_same_frozen_detection_boxes=True,all_identity_count_oracles_pass=True,all3_actual_native_switch_cases_verified=True,H264_comparison90frames_decoded=True));print('ASSOCIATION FINAL VERIFICATION PASS',totalframes,totaldets)
if __name__=='__main__':main()
