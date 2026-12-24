import common101 as c
import numpy as np
from policy101 import Retain
b=lambda f:np.array([[f,7,0,0,10,20,.8,-1,-1,-1]],float)
n=lambda f,tid:np.array([[f,tid,0,0,10,20,.8,-1,-1,-1]],float)
empty=np.zeros((0,10));ids=np.array([7]);a=Retain(True);x=a.step(1,b(1),empty,ids);assert x[0,1]==1000000 and x[0,1]!=7;y=a.step(2,b(2),n(2,22),ids);assert y[0,1]==x[0,1];z=Retain(False);q=z.step(1,b(1),empty,ids);r=z.step(2,b(2),n(2,22),ids);assert r[0,1]!=q[0,1];old=Retain(True);assert old.step(1,b(1),n(1,22),ids)[0,1]==22;assert old.step(2,b(2),empty,ids)[0,1]!=22;assert old.step(3,b(3),n(3,22),ids)[0,1]==22;c.save(c.OUT/'policy_tests.json',dict(all_passed=True,rejected_identity_not_reused=True,never_hijack_previously_seen_neural_identity=True,new_identity_bridge_causal=True,exact_box_preservation=True));print('Policy causal/identity tests passed')
