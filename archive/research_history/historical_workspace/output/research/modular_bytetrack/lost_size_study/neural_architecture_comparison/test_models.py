"""Architecture shapes, real gradient updates, padding and TCN causality."""
import json,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent));sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent.parent/'ambiguity_recovery'))
from networks import KINDS,create_model,fit_scaler,transform
from neural_tracker import Tracker,Config
from size_tracker import Tracker as Reference


def main():
    torch.set_num_threads(2);torch.manual_seed(29)
    rng=np.random.default_rng(29);b=rng.normal(size=(5,16)).astype(np.float32)
    h=rng.normal(size=(5,5,6)).astype(np.float32);lengths=np.array([1,2,3,4,5])
    corrupted=h.copy();corrupted[np.arange(5)[None]>=lengths[:,None]]=1e4
    scaler=fit_scaler(b,h,lengths);x=transform(b,h,lengths,scaler);xx=transform(b,corrupted,lengths,scaler)
    params={}
    for kind in KINDS:
        model=create_model(kind);model.eval();params[kind]=sum(p.numel() for p in model.parameters())
        logits=model(*x);assert logits.shape==(5,) and torch.isfinite(logits).all()
        assert torch.allclose(logits,model(*xx),atol=1e-7),'Padded future data leaked'
        if kind!='mlp':
            raw=x[1].clone();raw[torch.arange(5)[None]>=x[2][:,None]]=1e4
            assert torch.allclose(logits,model(x[0],raw,x[2]),atol=1e-6)
        initial={k:v.detach().clone() for k,v in model.state_dict().items()}
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        loss=torch.nn.BCEWithLogitsLoss()(logits,torch.tensor([0.,1.,0.,1.,1.]));loss.backward();opt.step()
        assert any(not torch.equal(v,model.state_dict()[k]) for k,v in initial.items())
        other=create_model(kind);other.load_state_dict(model.state_dict());other.eval()
        assert torch.allclose(model(*x),other(*x),atol=1e-7)
    tcn=create_model('tcn');a=tcn.encode(x[1]);future=x[1].clone();future[:,4]=1e5
    assert torch.allclose(a[:,:4],tcn.encode(future)[:,:4],atol=1e-6)
    high=[[0.,0.,40.,120.,.9]];cfg=Config(low_recovery_gap=1,hold_lost_size=True)
    old=Reference(cfg);new=Tracker(cfg,pair_scorer=lambda b,h,l,m:np.ones(len(b)))
    for detections in [high,[],high,[],[],high,high]:assert old.update(detections)==new.update(detections)
    result=dict(parameters=params,all4_real_gradient_updates=True,all4_state_dict_roundtrips=True,
        all4_padding_protected=True,GRU_LSTM_packed_length_and_TCN_last_valid=True,
        TCN_strict_left_causality=True,allone_tracker_control_equal=True)
    (HERE/'test_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
