import common123 as c
import numpy as np
from types import SimpleNamespace
from policy123 import weights,Policy
def main():
 x=np.array([[.82,.80]],np.float32);m=np.ones_like(x,bool);w,_,_=weights(x,m,.1);assert np.allclose(w,.2,atol=1e-6)
 x=np.array([[.95,.50]],np.float32);w,_,_=weights(x,np.ones_like(x,bool),.1);assert np.array_equal(w,np.ones_like(w))
 x=np.array([[.82],[.80]],np.float32);w,_,_=weights(x,np.ones_like(x,bool),.1);assert np.allclose(w,.2,atol=1e-6)
 x=np.array([[.8,.8]],np.float32);w,_,_=weights(x,np.ones_like(x,bool),.1);assert not w.any()
 x=np.array([[.9,.89]],np.float32);mask=np.array([[True,False]]);w,_,_=weights(x,mask,.1);assert np.array_equal(w,np.ones_like(w))
 x=np.array([[.9]],np.float32);w,_,_=weights(x,np.ones_like(x,bool),.1);assert w[0,0]==1
 x=np.array([[.9,.1],[.89,.2]],np.float32);mask=np.ones_like(x,bool);w,_,_=weights(x,mask,.1);assert w[0,0]<.11
 try:weights(x,mask,0);raise AssertionError('invalid tau accepted')
 except ValueError:pass
 # Callback: exactly preserve no-op and missing-descriptor/forbidden edges.
 pool=[SimpleNamespace(id=1,last_seen=0,state='tracked',history=[(0,np.array([0.,0.,10.,10.]),.9)])];v=np.zeros((2,512),np.float32);v[:,0]=[.82,.80];v[:,1]=np.sqrt(1-v[:,0]**2);template=np.zeros(512,np.float32);template[0]=1
 t=SimpleNamespace(frame=1,gallery={1:(template,template,0)},config=SimpleNamespace(high_iou=.3,low_iou=.5));d=np.array([[0,0,10,10,.9],[0,0,10,10,.8]],float);ov=np.array([[.7,.6]]);r=np.array([[-.3,.2]]);a=np.array([[True,True]])
 q=Policy(dict(mode='fixed',weight=1.));z,b=q.apply(t,'high',pool,[0,1],ov,{},d,v,r,a);assert z.tobytes()==r.tobytes() and b is a
 q=Policy(dict(mode='adaptive',tau=.1));z,b=q.apply(t,'high',pool,[0,1],ov,{},d,v,r,a);expected=r+(1-.2)*(np.log(ov/.3)-np.log(np.array([[.82,.80]])/.8));assert np.allclose(z,expected,atol=2e-6) and np.array_equal(b,a)
 v[1]=0;a[0,1]=False;q=Policy(dict(mode='fixed',weight=0.));z,b=q.apply(t,'high',pool,[0,1],ov,{},d,v,r,a);assert z[0,1]==r[0,1] and b[0,1]==False
 result=dict(row_near_tie_downweighted=True,column_rivalry_downweighted=True,clear_margin_keeps_weight1=True,ties_weight0=True,singleton_preserves_baseline=True,forbidden_competitors_ignored=True,invalid_tau_rejected=True,no_op_bit_exact=True,blend_equation_verified=True,missing_descriptor_and_gate_preserved=True)
 c.save(c.OUT/'mechanism_tests.json',result);print(result)
if __name__=='__main__':main()
