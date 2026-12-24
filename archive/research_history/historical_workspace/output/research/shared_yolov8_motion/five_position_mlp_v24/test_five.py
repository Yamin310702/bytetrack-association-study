import settings_five as s
from features_five import vector,cv5
from runtime_five import centres
from network_five import PositionMLP
from id_tracker import Track
from kalman import KalmanFilter
import numpy as np,torch

def main():
    torch.set_num_threads(1);torch.manual_seed(77);times=[0,2,5,7,9];hist=[]
    for t in times:
        center=np.array([100+3*t,200-2*t],float);box=np.r_[center-[10,20],center+[10,20]];hist.append((t,box,.9))
    x,last,wh=vector(hist,12,30);assert np.max(np.abs(last+wh*cv5(x)-[136,176]))<1e-5
    shifted=[(t+100,b+np.array([500,-300,500,-300]),sc) for t,b,sc in hist];xx,_,_=vector(shifted,112,30);assert np.array_equal(x,xx)
    scaled=[(t,b*np.array([2,.5,2,.5]),sc) for t,b,sc in hist];xx,_,_=vector(scaled,12,30);assert np.array_equal(x,xx)
    failed=False
    try:vector(hist,9,30)
    except AssertionError:failed=True
    assert failed
    model=PositionMLP([0]*16,[1]*16).eval();assert sum(p.numel() for p in model.parameters())==1666;t=s.Tracker(30);t.frame=9;t.tracks=[Track(1,hist[-1][1].copy(),KalmanFilter(hist[-1][1]),9,True,history=hist)]
    a,_=centres(t,12,30,'MLP',model);t.tracks[0].filter.x[:2]+=10000;b,_=centres(t,12,30,'MLP',model);assert np.array_equal(a[1],b[1]);assert centres(t,12,30,'BLEND',model,alpha_KF=1)[0]=={}
    t.tracks[0].history=hist[:4];assert centres(t,12,30,'MLP',model)[0]=={}
    original={k:v.clone() for k,v in model.state_dict().items()};opt=torch.optim.SGD(model.parameters(),lr=.01);loss=(model(torch.from_numpy(x)[None])-torch.tensor([[.5,-.2]])).square().mean();loss.backward();assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters());opt.step();assert any(not torch.equal(v,original[k]) for k,v in model.state_dict().items() if k.startswith('net.'));assert torch.equal(model.mean,original['mean']) and torch.equal(model.std,original['std'])
    s.save(s.OUT/'unit_tests.json',dict(irregular_time_constant_velocity_exact=True,translation_time_shift_and_anisotropic_scale_equivariant=True,no_future_query_allowed=True,MLP_prediction_independent_of_KF_state=True,alpha_KF1_exact_KF_dispatch=True,cold_start_exact_KF_fallback=True,real_backprop_optimizer_changes_neural_weights=True,scaler_buffers_unchanged=True,parameters1666=True));print('FIVE-POSITION UNIT TESTS PASS')
if __name__=='__main__':main()
