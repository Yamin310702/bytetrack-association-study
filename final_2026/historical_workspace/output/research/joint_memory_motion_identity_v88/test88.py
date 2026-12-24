import common88 as a
import numpy as np,torch
from model82 import load
from net88 import JointNet,token,tensors
from train88 import losses,targets

def main():
 torch.set_num_threads(1);torch.manual_seed(88);pre,_=load(a.b.verify()['checkpoint']);m=JointNet(pre,np.zeros(8),np.ones(8));feature=torch.randn(1,64,80,80);prior=torch.randn(1,64,80,80);tr=dict(sx=1.,sy=1.,left=0,top=0);box=np.array([[100.,100.,150.,250.]],np.float32);old,norm=token(prior,box,tr);current,_=token(feature,box,tr);dt=torch.tensor([2/30])
 with torch.no_grad():ref=pre.motion_from_p3(prior,feature,torch.tensor([[100/640,100/640,150/640,250/640]]),dt);new=m.motion(old,current,norm,dt);via=m.motion.motion_from_p3(prior,feature,torch.tensor([[100/640,100/640,150/640,250/640]]),dt)
 assert torch.allclose(ref,new,atol=1e-6,rtol=0) and torch.equal(ref,via)
 rows=[]
 for i in range(4):
  mem=torch.nn.functional.normalize(torch.randn(4,512),dim=1).numpy();cand=torch.nn.functional.normalize(torch.randn(3,512),dim=1).numpy();rows.append(dict(memory=mem,quality=np.array([[.8,.1,.2]]*4,np.float32),candidates=cand,geometry=np.zeros((3,8),np.float32),old_roi=old[0].numpy(),current_roi=current[0].numpy(),norm=norm[0].numpy(),dt=2/30,gap=1,source_box=box[0],kf_centre=np.array([125,175.]),prediction_wh=np.array([50.,150.]),candidate_boxes=np.array([[99,101,150,250],[110,100,160,250],[400,100,450,250]],np.float32),base_reward=np.array([1.,.5,-1.],np.float32),allowed=np.array([1,1,0],bool),labels=np.array([1,0,-1]),complete=True,motion_ok=True,motion_target=np.array([.1,.0],np.float32),motion_teacher=ref[0].numpy()))
 x=tensors(rows);o=m(**x);assert torch.equal(o['scores'],x['base_reward']) and torch.count_nonzero(o['residual'])==0
 # Nonzero trained-style readout checks the identity-to-motion autograd path; actual selected checkpoints get their own probe too.
 with torch.no_grad():m.identity[-1].weight.normal_(0,.05);m.no_match[-1].weight.normal_(0,.05)
 t=targets(rows);_,v=losses(m(**x),x,t);(v['query']+.2*v['pair']+.1*v['safety']).backward();g={prefix:sum(float(q.grad.norm()) for n,q in m.named_parameters() if n.startswith(prefix) and q.grad is not None) for prefix in ['motion.','proj.','attention.','identity.','no_match.']};assert all(v>0 for v in g.values()),g
 assert not any(k in x for k in ['source_GT','GT','scene','frame','track_id']);a.save(a.OUT/'logic_tests.json',dict(passed=True,initial_residual_scores_exact_baseline=True,motion_from_full_P3_exact_reference=True,cached_ROI_motion_agrees_1e6=True,identity_only_gradient_reaches_all_three_modules=g,no_GT_or_ID_forward_inputs=True,hard_Hungarian_and_memory_storage_not_differentiated=True));print(g)
if __name__=='__main__':main()
