"""Meaningful neural-gate scope, feature causality and disabled-control checks."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent));sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent.parent/'ambiguity_recovery'))
from neural_tracker import Tracker,Config
from size_tracker import Tracker as Reference
from network import PairMLP,fit_scaler,transform
import torch


def main():
    high=[[0.,0.,40.,120.,.9]];low=[[0.,0.,40.,120.,.2]]
    observed=[]
    def ones(b,h,l,meta):
        assert np.isfinite(b).all() and np.isfinite(h).all()
        assert b.shape[1]==16 and h.shape[1:]==(5,6)
        assert all(max(q['history_frames'])<q['frame'] for q in meta)
        observed.extend(meta);return np.ones(len(b))
    def zeros(b,h,l,meta):return np.zeros(len(b))
    cfg=Config(low_recovery_gap=1,hold_lost_size=True)
    for d,stage in [(high,'high'),(low,'recovery')]:
        a=Tracker(cfg,pair_scorer=ones);b=Tracker(cfg,pair_scorer=zeros)
        for t in [a,b]:t.update(high);t.update([])
        assert a.update(d)[0][1]==1 and a.events[-1]['stage']==stage
        assert b.update(d)==[]
    # The learned scorer cannot veto active tracks or create low-score births.
    t=Tracker(cfg,pair_scorer=zeros);t.update(high);assert t.update(high)[0][1]==1
    t=Tracker(cfg,pair_scorer=ones);assert t.update(low)==[]
    # Even an all-one network cannot restore an edge excluded by the IoU proposal gate.
    t=Tracker(cfg,pair_scorer=ones);t.update(high);t.update([]);n=len(observed)
    assert t.update([[500,500,540,620,.9]])==[] and len(observed)==n
    # Baseline preservation includes all-one callback and all past/current feature extraction.
    rng=np.random.default_rng(29);a=Reference(cfg);b=Tracker(cfg,pair_scorer=ones)
    for _ in range(150):
        n=int(rng.integers(0,7));xy=rng.uniform(0,150,(n,2));d=np.c_[xy,xy+[40,120],rng.uniform(.1,1,n)]
        assert a.update(d)==b.update(d)
        for x,y in zip(a.tracks,b.tracks,strict=True):
            assert x.id==y.id and np.array_equal(x.filter.x,y.filter.x) and np.array_equal(x.filter.P,y.filter.P)
    b=np.zeros((4,16),np.float32);h=np.zeros((4,5,6),np.float32);lengths=np.array([1,2,3,5])
    scale=fit_scaler(b,h,lengths);features=transform(b,h,lengths,scale);net=PairMLP()
    assert sum(p.numel() for p in net.parameters())==2209 and net(*features).shape==(4,)
    # Ensure an actual BCE gradient can update learned weights.
    before=[p.detach().clone() for p in net.parameters()];opt=torch.optim.AdamW(net.parameters(),lr=.001)
    loss=torch.nn.BCEWithLogitsLoss()(net(*features),torch.tensor([0.,1.,0.,1.]));loss.backward();opt.step()
    assert any(not torch.equal(x,y) for x,y in zip(before,net.parameters()))
    result=dict(lost_high_and_recovery_gates_work=True,active_and_birth_scope_preserved=True,
        below_IoU_gate_not_rescuable_by_network=True,past_only_features_checked=True,
        allone150_frame_outputs_states_exact=True,MLP_parameters=2209,actual_gradient_weight_update=True)
    (HERE/'test_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
