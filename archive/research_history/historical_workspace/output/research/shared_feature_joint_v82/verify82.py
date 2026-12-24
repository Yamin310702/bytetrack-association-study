import bootstrap82 as b
import json,csv,numpy as np

def geometry_test():
 import torch
 from types import SimpleNamespace as NS
 from infer82 import corrections
 class M:
  def motion_from_p3(self,past,current,boxes,dt,ix):
   assert torch.allclose(dt,torch.tensor([2/30.]));assert boxes.shape==(1,4);return torch.tensor([[.2,0.]])
 filt=NS(F=np.block([[np.eye(4),np.eye(4)],[np.zeros((4,4)),np.eye(4)]]),x=np.array([100.,60.,20.,40.,2.,0.,0.,0.]),P=np.eye(8))
 trk=NS(id=1,confirmed=True,state='lost',last_seen=1,box=np.array([90.,40.,110.,80.]),filter=filt);t=NS(frame=2,tracks=[trk]);feat=torch.zeros(1,64,2,2);tr=dict(sx=1.,sy=1.,left=0,top=0);before=filt.x.copy();cov=filt.P.copy();cc,aa=corrections(M(),t,{1:feat},feat,tr,30.)
 np.testing.assert_allclose(cc[1],[102.5,60.],rtol=0,atol=1e-6);assert np.array_equal(before,filt.x) and np.array_equal(cov,filt.P);assert aa[0]['gap']==1
 assert corrections(M(),t,{1:feat},feat,tr,30.,0)==({},[])
 t.frame=6;assert corrections(M(),t,{1:feat},feat,tr,30.)==({},[])
 return True

def main():
 geometry_ok=geometry_test();p=b.verify();ds=json.loads((b.OUT/'data_checks.json').read_text());assert ds['train_pairs']==48 and ds['validation_pairs']==12 and ds['train_validation_frame_disjoint'];s={a:json.loads((b.OUT/'models'/a/'summary.json').read_text()) for a in p['arms']};assert all(r['epochs']==2 and r['updates']==96 and r['initial_state_matched'] and r['batch_orders_matched'] and r['all_frozen_parameters_buffers_unchanged'] for r in s.values());assert s['frozen_motion']['changed_YOLO_tensors']==0 and s['joint_motion']['changed_YOLO_tensors']>0;g=s['joint_motion']['motion_only_gradient'];assert g['9']>0 and g['15']>0 and g['22']==0
 inf=json.loads((b.OUT/'inference_checks.json').read_text());assert len(inf)==6 and sum(r['baseline_archive_exact'] is True for r in inf)==3;assert sum(r['OSNet_fresh_exact_probes'] for r in inf)==9;assert all(r['same_detections_and_vectors_within_arm'] and not r['GT_runtime'] for r in inf);assert sum(r['frames'] for r in inf)==5574
 amend=json.loads((b.OUT/'orchestration_amendment.json').read_text());assert amend['original_plan_sha256']==b.sha(b.OUT/'plan.json') and amend['joint_scientific_code_sha256']==b.sha(b.HERE/'infer82.py');assert all((b.OUT/'jobs'/f'{a}_{scene}'/'worker_complete.json').exists() for a,scene in amend['jobs']);native=list(csv.DictReader((b.OUT/'tracking/validation/independent_identity.csv').open()));assert len(native)==12 and all(r['independent_exact']=='True' for r in native);summary=json.loads((b.OUT/'summary.json').read_text());assert summary['joint_gradients_proven'] and summary['single_seed_pilot'];r=dict(passed=True,analytic_blend_gap_and_nonmutating_KF_check=geometry_ok,actual_joint_training=True,motion_only_gradient_to_backbone9_and_neck15=True,detection_head_motion_gradient_zero_expected=True,joint_YOLO_weights_changed=True,frozen_YOLO_unchanged=True,all_BN_buffers_and_other_frozen_tensors_unchanged=True,identical_initial_weights_and_batches=True,train_validation_images_disjoint=True,training_updates_per_arm=96,retained_fresh_image_inference_frames=5574,V71_archive_exact_controls=3,frozen_all_frame_E4_detection_exact=True,OSNet_exact_probe_frames=9,within_detector_motion_on_off_detections_identical=True,native_independent_IDTP_checks=12,no_GT_inference=True,no_09_13_or_V67=True,no_threshold_or_epoch_sweep=True,single_seed_pilot_only=True,parallel_orchestration_only_no_scientific_changes=True);b.save(b.OUT/'completion.json',r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
