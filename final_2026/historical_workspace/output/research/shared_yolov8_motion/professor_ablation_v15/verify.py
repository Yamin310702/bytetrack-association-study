"""Final invariant and runnable-video checks; no new hyperparameter search."""
import protocol as q
import torch,json,numpy as np,cv2
from pathlib import Path
def exact(a,b):
    # Model runtime's older NumPy assert_array_equal has shown large-array
    # temporary/mask corruption; exact shape/dtype/byte comparison avoids it.
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def main():
    plan=q.freeze();torch.set_num_threads(1);initial=q.JointModel().state_dict();frozen=json.loads((q.OUT/'checkpoints_frozen.json').read_text())
    assert q.digest(q.BASE.prior.source.OUT/'data_inventory.json')==plan['inventory_sha256'];assert q.digest(q.BASE.prior.source.OUT/'scaler.json')==plan['scaler_sha256']
    count=0
    for r in frozen:
        assert q.digest(Path(r['path']))==r['sha256'];state=torch.load(r['path'],map_location='cpu',weights_only=False)['state_dict']
        for k,v in state.items():
            if any(k.endswith(s) for s in ['running_mean','running_var','num_batches_tracked']) or '.dfl.' in k:assert torch.equal(v,initial[k]),(r['arm'],r['seed'],k)
        count+=1
    for phase in ['validation','evaluation']:
        for arm in q.ARMS:
            root=q.OUT/'arms'/arm/'tracking'/phase;meta=json.loads((root/'inference.json').read_text());checks=json.loads((root/'metric_checks.json').read_text());assert meta['motion_off_on_share_detections'] and meta['raw_NMS_input_unchanged'] and not meta['GT_used'];assert all(checks.values())
        for scene in q.reference.split(phase):
            root=q.OUT/'arms/frozen_motion/tracking'/phase;reference=np.loadtxt(root/'MOT17/trackers/s20261201_r640_a000/data'/f'{scene}.txt',delimiter=',')
            cache0=np.load(root/'detections/s20261201_r640'/f'{scene}.npz')
            for seed in q.SEEDS[1:]:
                arr=np.loadtxt(root/'MOT17/trackers'/f's{seed}_r640_a000/data'/f'{scene}.txt',delimiter=',');exact(reference,arr)
                cache=np.load(root/'detections'/f's{seed}_r640'/f'{scene}.npz')
                for k in ['boxes','offsets','ap_boxes','ap_offsets']:exact(cache0[k],cache[k])
    video=q.OUT/'joint_30frames.mp4';actual=np.loadtxt(video.with_suffix('.txt'),delimiter=',').reshape(-1,10);expected=np.loadtxt(q.OUT/'arms/joint/tracking/evaluation/MOT17/trackers/s20261201_r640_a100/data/MOT17-02-FRCNN.txt',delimiter=',').reshape(-1,10);exact(actual,expected[expected[:,0]<=30])
    cap=cv2.VideoCapture(str(video));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==30 and cap.read()[0];cap.release()
    q.save(q.OUT/'verification.json',dict(all9_checkpoint_hashes_preserved=True,BN_running_stats_and_DFL_exact_initial_all9=True,immutable_inventory_and_scaler_preserved=True,
        same_checkpoint_motion_off_on_use_same_detections=True,frozen_detector_all3seed_caches_and_alpha0_exports_exact=True,all_native_and_independent_metrics_checks=True,
        standalone_joint_video_runner_exact30frames=True,video30frames_decodable=True,large_array_equality_checked_by_shape_dtype_bytes=True,loss_specific_gradient_checks=json.loads((q.OUT/'gradient_checks.json').read_text())))
    print('ALL MODULE VERIFICATION CHECKS PASS')
if __name__=='__main__':main()
