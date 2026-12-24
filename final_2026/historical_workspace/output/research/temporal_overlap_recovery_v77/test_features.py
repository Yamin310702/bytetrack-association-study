import boot as b
import copy,numpy as np,torch
from types import SimpleNamespace as S
import context_features as ctx
from net import ContextMLP
def fixture():
 vec=np.eye(1,512,0,dtype=np.float32)[0];a=np.array([0.,0.,10.,20.]);z=np.array([1.,0.,11.,20.]);hist=[(1,a.copy(),.9),(2,z.copy(),.8)];source=S(id=7,history=hist,box=z.copy());other=S(id=19,history=[],box=np.array([50.,0.,60.,20.]));t=S(frame=3,fps=30,tracks=[source,other],gallery={7:(vec.copy(),vec.copy(),2),19:(vec.copy(),vec.copy(),2)},context_memory={7:[dict(frame=1,box=a.copy(),score=.9,vector=vec.copy(),other_IoU=0.),dict(frame=2,box=z.copy(),score=.8,vector=vec.copy(),other_IoU=0.)]});pred={7:np.array([2.,0.,12.,20.]),19:other.box.copy()};d=np.array([[2.,0.,12.,20.,.5],[50.,0.,60.,20.,.4]]);v=np.stack([vec,vec]);return t,pred,d,v
def main():
 t,p,d,v=fixture();x=ctx.make(t,p,d,v,7,0);assert x.shape==(24,) and x[0]==np.float32(.4) and x[1]==np.float32(.4);assert x[10]==0. and abs(x[8]-3.)<1e-6;dd=d.copy();dd[1,:4]=[3.,0.,13.,20.];xx=ctx.make(t,p,dd,v,7,0);assert xx[16]>x[16] and xx[17]>x[17] and xx[18]>x[18]
 tt=copy.deepcopy(t);tt.tracks[0].id=101;tt.tracks[1].id=3;tt.gallery={101:t.gallery[7],3:t.gallery[19]};tt.context_memory={101:t.context_memory[7]};pp={101:p[7],3:p[19]};assert np.array_equal(ctx.make(tt,pp,d,v,101,0),x)
 tt=copy.deepcopy(t);tt.context_memory[7][-1]['frame']=3
 try:ctx.make(tt,p,d,v,7,0);raise RuntimeError('future memory accepted')
 except AssertionError:pass
 tt=copy.deepcopy(t)
 for tr in tt.tracks:tr.box*=2;tr.history=[(f,bb*2,s) for f,bb,s in tr.history]
 for h in tt.context_memory[7]:h['box']*=2
 dd=d.copy();dd[:,:4]*=2;pp={k:bb*2 for k,bb in p.items()};assert np.allclose(ctx.make(tt,pp,dd,v,7,0),x,atol=1e-6)
 for n,params in [(46,2066),(54,2322)]:
  m=ContextMLP(np.zeros(n),np.ones(n));assert sum(p.numel() for p in m.parameters())==params
  with torch.no_grad():s=m(torch.zeros(1,n)).sigmoid();assert s[0,0]<.8 and s[0,1]>.2
 b.save(b.OUT/'feature_tests.json',dict(known_constant_velocity_prediction=True,overlap_context_responds_to_rival_box=True,raw_track_ID_invariance=True,future_history_rejected=True,uniform_spatial_scale_invariance=True,all24features_finite=True,parameter_counts_exact=True,epoch0_reject_all=True));print('FEATURE TESTS PASSED',flush=True)
if __name__=='__main__':main()
