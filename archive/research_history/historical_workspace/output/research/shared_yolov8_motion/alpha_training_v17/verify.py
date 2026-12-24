"""Preserve controls and verify selected matched-alpha runner, no model reselection."""
import alpha_config as q
import torch,json,numpy as np,cv2,sys
from pathlib import Path
def exact(a,b):assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def main():
    plan=q.freeze();torch.set_num_threads(1);initial=q.source.JointModel().state_dict();entries=json.loads((q.OUT/'training_frozen.json').read_text());selection=json.loads((q.OUT/'selection.json').read_text());selected=selection['selected_alpha']
    assert q.digest(q.OUT/'selection.json')==json.loads((q.OUT/'selection_frozen.json').read_text())['sha256'];assert q.digest(q.OUT/'training_frozen.json')==selection['training_frozen_sha256']
    assert all(json.loads((q.OUT/'training_tests.json').read_text()).values());assert all(json.loads((q.OUT/'matched_training_checks.json').read_text()).values())
    for path,h in plan['source_sha256'].items():assert q.digest(q.HERE.parent/path)==h
    assert q.digest(q.source.BASE.prior.source.OUT/'data_inventory.json')==plan['inventory_sha256'];assert q.digest(q.source.BASE.prior.source.OUT/'scaler.json')==plan['scaler_sha256']
    for row in entries:
        assert q.digest(Path(row['path']))==row['sha256'];state=torch.load(row['path'],map_location='cpu',weights_only=False)['state_dict']
        for key,value in state.items():
            if any(key.endswith(s) for s in ['running_mean','running_var','num_batches_tracked']) or '.dfl.' in key:assert torch.equal(value,initial[key])
        if row['alpha']<1:
            meta=torch.load(row['path'],map_location='cpu',weights_only=False);assert meta['alpha_in_training_loss'] and meta['train_alpha']==row['alpha']
    for phase,alphas in [('validation',q.ALPHAS),('evaluation',sorted({1.,selected}))]:
        assert all(json.loads((q.OUT/f'{phase}_metric_checks.json').read_text()).values())
        for alpha in alphas:
            root=q.OUT/'arms'/q.arm(alpha)/'tracking'/phase;info=json.loads((root/'inference.json').read_text());assert info['scale_exactly_once'];assert all(json.loads((root/'checks.json').read_text()).values())
    video=q.OUT/'selected_30frames.mp4';meta=json.loads(video.with_suffix('.json').read_text());assert meta['train_alpha']==selected and meta['inference_alpha']==selected
    actual=np.loadtxt(video.with_suffix('.txt'),delimiter=',').reshape(-1,10);expected=np.loadtxt(q.OUT/'arms'/q.arm(selected)/'tracking/evaluation/MOT17/trackers'/f's{q.SEEDS[0]}_r640_a{round(selected*100):03d}'/'data/MOT17-02-FRCNN.txt',delimiter=',').reshape(-1,10);exact(actual,expected[expected[:,0]<=30])
    cap=cv2.VideoCapture(str(video));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==30 and cap.read()[0];cap.release()
    q.save(q.OUT/'verification.json',dict(all9_checkpoint_hashes_and_original_sources_preserved=True,BN_stats_DFL_fixed_all9=True,initializations_data_orders_720updates_matched=True,nonzero_alpha_motion_backprop_verified=True,alpha1_three_step_code_parity=True,selection_hash_preserved_after_evaluation=True,all_native_independent_identity_and_FN_checks=True,standalone_matched_alpha_runner_exact30frames=True,video30frames_decodable=True,scaling_exactly_once=True))
    q.save(q.OUT/'model_runtime.json',dict(python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,executable=sys.executable,metric_runtime='/opt/homebrew/Caskroom/miniforge/base/bin/python',environment_upgraded=False))
    print('ALL ALPHA TRAINING VERIFICATION CHECKS PASS')
if __name__=='__main__':main()
