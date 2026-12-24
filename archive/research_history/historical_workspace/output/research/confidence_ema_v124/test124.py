import common124 as c
import numpy as np
from ema124 import quality,blend,Rate
def main():
 rng=np.random.default_rng(124);old=rng.normal(size=512).astype(np.float32);old/=np.linalg.norm(old);ref=old.copy()
 for k in range(300):
  v=rng.normal(size=512).astype(np.float32);v/=np.linalg.norm(v);ref=.9*ref+.1*v;ref/=np.linalg.norm(ref);old=blend(old,v,.1);assert old.tobytes()==ref.tobytes()
 assert blend(old,v,0).tobytes()==old.tobytes()
 for beta in [.001,.025,.05,.075,.1]:assert abs(np.linalg.norm(blend(old,v,beta))-1)<1e-6
 d=np.array([[0,0,10,10,.7],[5,0,15,10,.9],[0,0,10,10,.2]],float);trust,o=quality(d)
 assert np.allclose(trust,[.25,.75,0]) and np.allclose(o,[.5,.5,1.])
 # Low-score box is not an overlapping contaminant in this fixed proxy.
 _,z=quality(np.array([[0,0,10,10,.8],[0,0,10,10,.2]]));assert z[0]==0
 r=Rate(dict(mode='joint',power=1));r.prepare(d);e=dict(frame=1,track_id=1,det_index=0,stage='high');assert abs(r.beta(e)-.0125)<1e-12
 r=Rate(dict(mode='joint',power=2));r.prepare(d);assert abs(r.beta(e)-.00625)<1e-12
 r=Rate(dict(mode='confidence'));r.prepare(d);assert abs(r.beta(e)-.025)<1e-12
 r=Rate(dict(mode='overlap'));r.prepare(d);assert abs(r.beta(e)-.05)<1e-12
 r=Rate(dict(mode='fixed',beta=.1));r.prepare(d);assert r.beta(e)==.1
 events=[dict(e,stage='low'),dict(e,stage='recovery')];ss=r.stats(events,{1},np.stack([old,old,old]));assert all(s['kind']=='no_EMA_write' and s['beta'] is None for s in ss)
 ss=r.stats([e],set(),np.stack([old,old,old]));assert ss[0]['kind']=='first_sample_initialization' and ss[0]['beta'] is None
 a,b=quality(np.empty((0,5)));assert len(a)==len(b)==0
 result=dict(noop_300_steps_bit_exact=True,beta_zero_keeps_vector_bit_exact=True,unit_norm_preserved=True,confidence_scaling_verified=True,asymmetric_overlap_not_IoU=True,low_score_others_excluded_from_overlap=True,joint_and_square_coefficients_verified=True,no_low_or_recovery_writes=True,first_sample_rule_unchanged=True,empty_frame_supported=True)
 c.save(c.OUT/'mechanism_tests.json',result);print(result)
if __name__=='__main__':main()
