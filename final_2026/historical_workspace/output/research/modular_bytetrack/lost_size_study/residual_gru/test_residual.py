"""Exact F1 identity at zero correction, scope, bounds and real learning."""
import json,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent.parent));sys.path.insert(0,str(HERE.parent.parent/'ambiguity_recovery'))
from residual_tracker import Tracker,Config
from size_tracker import Tracker as Reference
from residual_features import apply_correction,LIMITS
from residual_network import ResidualGRU,fit_scaler,transform,predictor


def main():
    torch.set_num_threads(2);rng=np.random.default_rng(30)
    b=rng.normal(size=(5,13)).astype(np.float32);h=rng.normal(size=(5,5,6)).astype(np.float32);ll=np.arange(1,6)
    scale=fit_scaler(b,h,ll);net=ResidualGRU();x=transform(b,h,ll,scale)
    assert sum(p.numel() for p in net.parameters())==2244
    assert torch.equal(net(*x),torch.zeros(5,4))
    initial={k:v.detach().clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),lr=.001)
    loss=torch.nn.functional.smooth_l1_loss(net(*x),torch.ones(5,4)*.2);loss.backward();opt.step()
    assert any(not torch.equal(v,net.state_dict()[k]) for k,v in initial.items())
    y=net(*x).detach().numpy();assert (np.abs(y)<=LIMITS+1e-6).all()
    corrupted=h.copy();corrupted[np.arange(5)[None]>=ll[:,None]]=1e5
    assert torch.allclose(net(*x),net(*transform(b,corrupted,ll,scale)),atol=1e-7)
    box=np.array([.123,2.789,40.456,123.987]);assert np.array_equal(apply_correction(box,box,np.zeros(4),1),box)
    assert np.array_equal(apply_correction(box,box,LIMITS,0),box)
    assert np.isfinite(apply_correction(box,box,LIMITS,1)).all()
    cfg=Config(low_recovery_gap=1,hold_lost_size=True)
    a=Reference(cfg);zero=Tracker(cfg,predictor=lambda b,h,l:np.zeros((len(b),4)))
    disabled=Tracker(cfg,predictor=lambda b,h,l:np.tile(LIMITS,(len(b),1)),gain=0)
    for _ in range(150):
        n=int(rng.integers(0,7));xy=rng.uniform(0,150,(n,2));d=np.c_[xy,xy+[40,120],rng.uniform(.1,1,n)]
        out=a.update(d);assert out==zero.update(d)==disabled.update(d)
        for old,new in zip(a.tracks,zero.tracks,strict=True):
            assert old.id==new.id and np.array_equal(old.filter.x,new.filter.x) and np.array_equal(old.filter.P,new.filter.P)
    calls=[]
    def record(b,h,l):calls.append(len(b));return np.zeros((len(b),4))
    t=Tracker(cfg,predictor=record);high=[[0,0,40,120,.9]]
    t.update(high);t.update(high);assert not calls
    t.update([]);t.update(high);assert calls==[1]
    result=dict(parameters=2244,zero_initialized_output_exact=True,zero_residual_and_gain0_150_frames_exact=True,
        Kalman_state_covariance_unmodified=True,correction_only_for_previously_lost=True,
        packed_history_padding_protected=True,bounded_positive_size_corrections=True,real_gradient_weight_update=True)
    (HERE/'test_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
