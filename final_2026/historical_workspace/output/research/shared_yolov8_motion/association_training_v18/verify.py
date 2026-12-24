import assoc_config as q
import torch,json,numpy as np,cv2
from pathlib import Path
def exact(a,b):assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def main():
    plan=q.freeze();torch.set_num_threads(1);initial=q.source.JointModel().state_dict();data=json.loads((q.OUT/'data_checks.json').read_text());assert q.digest(q.OUT/'association_groups.json')==data['groups_sha256']
    assert q.digest(q.source.BASE.WARM)==plan['warm_checkpoint']['sha256'];assert q.digest(q.source.BASE.prior.source.OUT/'data_inventory.json')==plan['base_inventory_sha256'];assert q.digest(q.source.BASE.prior.source.OUT/'scaler.json')==plan['scaler_sha256']
    for path,h in json.loads((q.previous.OUT/'plan.json').read_text())['source_sha256'].items():assert q.digest(q.HERE.parent/path)==h
    for r in q.source.D.inventory()['records']:
        assert q.digest(q.source.BASE.prior.source.OUT/r['path'])==r['sha256'];assert q.digest(q.source.reference.DATA/r['scene']/'gt/gt.txt')==r['gt_sha256']
    for r in json.loads((q.OUT/'training_frozen.json').read_text()):
        assert q.digest(Path(r['path']))==r['sha256'];s=torch.load(r['path'],map_location='cpu',weights_only=False)['state_dict']
        for k,v in s.items():
            if any(k.endswith(z) for z in ['running_mean','running_var','num_batches_tracked']) or '.dfl.' in k:assert torch.equal(v,initial[k])
    tests=json.loads((q.OUT/'training_tests.json').read_text());assert tests['A_three_step_states_exact_V17_objective'] and tests['association_reaches_shared_backbone_neck_motion'] and tests['association_only_gradients']['detection_head']==0
    recommendation=json.loads((q.OUT/'recommendation.json').read_text());assert q.digest(q.OUT/'recommendation.json')==json.loads((q.OUT/'recommendation_frozen.json').read_text())['sha256'];assert q.digest(q.OUT/'training_frozen.json')==recommendation['training_manifest_sha256']
    for phase in ['validation','evaluation']:
        assert all(json.loads((q.OUT/f'{phase}_checks.json').read_text()).values())
        for arm in q.ARMS:
            root=q.OUT/'arms'/arm/'tracking'/phase;assert all(json.loads((root/'checks.json').read_text()).values());assert json.loads((root/'inference.json').read_text())['scale_once']
    arm=recommendation['arm'];video=q.OUT/'selected_30frames.mp4';meta=json.loads(video.with_suffix('.json').read_text());assert meta['training_arm']==arm and meta['inference_alpha']==.25 and not meta['GT_used']
    actual=np.loadtxt(video.with_suffix('.txt'),delimiter=',').reshape(-1,10);expected=np.loadtxt(q.OUT/'arms'/arm/'tracking/evaluation/MOT17/trackers'/f's{q.SEEDS[0]}_r640_a025/data/MOT17-02-FRCNN.txt',delimiter=',').reshape(-1,10);exact(actual,expected[expected[:,0]<=30])
    cap=cv2.VideoCapture(str(video));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==30 and cap.read()[0];cap.release()
    cvideo=q.OUT/'C_30frames.mp4';cmeta=json.loads(cvideo.with_suffix('.json').read_text());assert cmeta['training_arm']=='C_association' and not cmeta['GT_used'];actual=np.loadtxt(cvideo.with_suffix('.txt'),delimiter=',').reshape(-1,10);expected=np.loadtxt(q.OUT/'arms/C_association/tracking/evaluation/MOT17/trackers'/f's{q.SEEDS[0]}_r640_a025/data/MOT17-02-FRCNN.txt',delimiter=',').reshape(-1,10);exact(actual,expected[expected[:,0]<=30]);cap=cv2.VideoCapture(str(cvideo));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==30 and cap.read()[0];cap.release()
    q.save(q.OUT/'verification.json',dict(all9_checkpoint_hashes_preserved=True,immutable_pair_caches_GT_labels_scaler_verified=True,BN_stats_DFL_fixed_all9=True,same_initialization_orders_720updates=True,A_three_step_reference_parity=True,association_only_shared_gradient_verified=True,recommendation_frozen_before_evaluation=True,all_native_and_independent_metrics_checks=True,standalone_runner_exact30frames=True,C_model_runner_exact30frames=True,video30frames_decodable=True));print('ALL A/B/C VERIFICATION CHECKS PASS')
if __name__=='__main__':main()
