"""Two exact replayed3-step prefixes; seed01 training checks fresh process too."""
import study as s
import torch,json
from torch import nn

def replay():
    seed=s.SEEDS[0];torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
    scaler=json.loads((s.base.prior.source.OUT/'scaler.json').read_text());m=s.JointModel(scaler['mean'],scaler['std']).train()
    opt=torch.optim.AdamW([dict(params=[p for p in m.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=m.head_parameters(),lr=1e-4)],weight_decay=1e-4)
    s.validation(m)
    records=s.D.records('train');losses=[]
    for i in torch.randperm(len(records),generator=gen).tolist()[:3]:
        b=s.D.load(records[i]['path']);opt.zero_grad(set_to_none=True);loss,_,_=m.objective(b,m(b));loss.backward()
        nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],10);opt.step();losses.append(float(loss.detach()))
    return {k:v.detach().clone() for k,v in m.state_dict().items()},losses

def main():
    s.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    a,la=replay();b,lb=replay();assert la==lb
    assert all(torch.equal(v,b[k]) for k,v in a.items())
    torch.save(dict(state_dict=a,losses=la),s.OUT/'deterministic_probe.pt')
    s.save(s.OUT/'determinism_checks.json',dict(single_thread=True,deterministic_algorithms=True,two_replayed_3step_states_bitwise_equal=True,
        losses=la,probe_sha256=s.digest(s.OUT/'deterministic_probe.pt'),initial_attempt_archived='initial_prefix_check',old_prefix_cause_unestablished=True))
    print('PASS: two3-step deterministic replays bitwise exact; saved probe for fresh-process verification.')
if __name__=='__main__':main()
