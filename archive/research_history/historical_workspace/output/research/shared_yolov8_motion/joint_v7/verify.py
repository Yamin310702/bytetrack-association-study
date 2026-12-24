"""Verify trained heads/shared updates, source integrity and model exports."""
import setup as s
from network import JointModel,load
import json
import torch

def main():
    torch.set_num_threads(4)
    plan=s.freeze();summaries=[]
    for seed in s.SEEDS:
        folder=s.OUT/'models'/f'joint_s{seed}';summary=json.loads((folder/'summary.json').read_text())
        for which in ['best','final']:
            checkpoint=folder/f'{which}.pt';assert s.digest(checkpoint)==summary[f'{which}_sha256']
            model,meta=load(checkpoint);assert meta['seed']==seed
            assert sum(p.numel() for p in model.head_parameters())==16034
            if which=='final':
                assert torch.count_nonzero(model.residual_head[-1].weight)>0
                warm=JointModel()
                for group,ps in model.parameter_groups().items():
                    if group=='motion_head':continue
                    old=warm.parameter_groups()[group]
                    assert any(not torch.equal(a,b) for a,b in zip(ps,old)),group
            assert not model.detector.model[-1].dfl.conv.weight.requires_grad
        summaries.append(summary)
    assert s.digest(s.WARM)==plan['warm_checkpoint_sha256']
    for record in s.prior.source_data.inventory()['records']:
        assert s.digest(s.prior.source.OUT/record['path'])==record['sha256']
    assert s.digest(s.prior.source.OUT/'data_inventory.json')==plan['data_inventory_sha256']
    assert s.digest(s.prior.source.OUT/'scaler.json')==plan['scaler_sha256']
    tracking=json.loads((s.OUT/'tracking_checks.json').read_text());assert all(tracking.values())
    export_count=0
    for path in (s.OUT/'tracking').glob('*/MOT17/trackers/*/data/*.txt'):
        metadata=json.loads(path.with_suffix('.json').read_text())
        assert s.digest(path)==metadata['prediction_sha256']
        export_count+=1
    assert export_count>0
    s.save(s.OUT/'verification.json',dict(all6_full_checkpoints_reload=True,all3_final_motion_heads_nonzero=True,
        all3_final_backbone_neck_detect_changed=True,motion_head_parameters=16034,source_images_targets_scaler_and_warm_checkpoint_unchanged=True,
        all_tracking_export_hashes_verified=export_count,tracking_checks=tracking))
    print('PASS: six joint checkpoints reload; all three final heads/shared detectors trained; source hashes unchanged.')
if __name__=='__main__':main()
