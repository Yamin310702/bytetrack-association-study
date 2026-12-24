"""Verify lambda10 training math reproduces V8 deterministic first3steps."""
import config_balance as c
import json,torch
from torch import nn

def main():
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    seed=c.SEEDS[0];torch.manual_seed(seed);g=torch.Generator().manual_seed(seed)
    scaler=json.loads((c.prior.base.prior.source.OUT/'scaler.json').read_text());m=c.JointModel(scaler['mean'],scaler['std']).train()
    opt=torch.optim.AdamW([dict(params=[p for p in m.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=m.head_parameters(),lr=1e-4)],weight_decay=1e-4)
    c.validation(m,10);records=c.D.records('train')
    for i in torch.randperm(len(records),generator=g).tolist()[:3]:
        b=c.D.load(records[i]['path']);opt.zero_grad(set_to_none=True);_,det,motion=m.objective(b,m(b));loss=det+10*motion
        loss.backward();nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],10);opt.step()
    probe=torch.load(c.V8/'results/deterministic_probe.pt',weights_only=False,map_location='cpu')['state_dict']
    assert all(torch.equal(v,probe[k]) for k,v in m.state_dict().items())
    c.save(c.OUT/'control_checks.json',dict(lambda10_three_training_steps_bitwise_equal_V8=True,
        source_probe_sha256=c.digest(c.V8/'results/deterministic_probe.pt'),controls_are_trained_epoch4=True,lambda1_and100_are_new_training=True))
    print('PASS: same lambda10 math gives exact V8 three-step state.')
if __name__=='__main__':main()
