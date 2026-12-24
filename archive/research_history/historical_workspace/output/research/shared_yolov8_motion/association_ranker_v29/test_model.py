import config as s
from tracker import Tracker
from network import RankMLP,loss_rows,scorer
from features import make,assign
import torch,numpy as np,copy

def main():
 torch.set_num_threads(1);torch.manual_seed(12);scaler=dict(pair_mean=[0]*18,pair_std=[1]*18,query_mean=[0]*9,query_std=[1]*9);m=RankMLP(scaler);assert sum(p.numel() for p in m.parameters())==1330
 p=torch.randn(2,3,18);q=torch.randn(2,9);a,b=m(p,q);assert torch.equal(a,torch.zeros_like(a)) and torch.equal(b,torch.zeros_like(b))
 labels=torch.tensor([[1,1,-1],[0,0,-1]]);scores=torch.tensor([[2.,1.,-100.],[2.,1.,-100.]],dtype=torch.float64,requires_grad=True);no=torch.tensor([.3,.3],dtype=torch.float64,requires_grad=True);v=loss_rows(scores,no,labels);den=torch.logsumexp(torch.tensor([2.,1.,.3],dtype=torch.float64),0);assert torch.allclose(v,torch.stack([den-torch.logsumexp(scores[0,:2],0),den-no[1]]),atol=1e-14);v.sum().backward();assert torch.equal(scores.grad[:,2],torch.zeros(2,dtype=torch.float64)) and no.grad[1]<0
 assert assign(np.array([[.2],[.4]]),np.ones((2,1),bool))==[(1,0)];assert assign(np.array([[-.1],[0.]]),np.ones((2,1),bool))==[]
 vec=np.zeros((2,512),np.float32);vec[0,0]=1;vec[1,:2]=[.8,.6];ious=s.previous.Tracker(30,0,None);ours=Tracker(30,'IoU');app=Tracker(30,'Appearance');learned=Tracker(30,'Learned',scorer(m));fixture=[]
 for f in range(1,7):
  d=np.array([[10+f,10,30+f,70,.9 if f!=3 else .4],[21-f,10,41-f,70,.9]],float);fixture.append(d);expected=ious.update(d,np.zeros((2,64),np.float32));actual=ours.update(d,vec);assert np.array_equal(np.array(expected),np.array(actual));aa=app.update(d,vec);bb=learned.update(d,vec);assert np.array_equal(np.array(aa),np.array(bb))
 # Gallery's low-score update exclusion on an isolated track.
 t=Tracker(30,'IoU');one=vec[:1];t.update(np.array([[0,0,20,60,.9]]),one);t.update(np.array([[1,0,21,60,.9]]),one);t.update(np.array([[2,0,22,60,.4]]),one);assert t.gallery[1][2]==2 and t.tracks[0].last_seen==3
 # Permutation invariance of causal features, including column competitors.
 pool=app.tracks;frame=7;d=fixture[-1].copy();pred={t.id:copy.deepcopy(t.filter).predict() for t in pool};ov=s.iou_matrix([pred[t.id] for t in pool],d[:,:4]);allowed=ov>=.3;pf,qf,cs,mask=make(pool,[0,1],d,vec,pred,app.gallery,frame,30,ov,allowed);order=list(reversed(range(len(pool))));pp,qq,_,_=make([pool[i] for i in order],[1,0],d,vec,pred,app.gallery,frame,30,ov[order][:,[1,0]],allowed[order][:,[1,0]]);assert np.allclose(pp,pf[order][:,[1,0]],atol=1e-6) and np.allclose(qq,qf[order],atol=1e-6)
 # Explicit no-match dominates a good appearance edge when learned query score is high.
 t=Tracker(30,'Learned',lambda p,q:(np.zeros(p.shape[:2]),np.full(len(q),10.)));t.update(np.array([[0,0,20,60,.9]]),one);assert t.update(np.array([[1,0,21,60,.9]]),one)==[]
 # Real backprop through zero-final initialization; hidden layers receive gradients after first update.
 opt=torch.optim.SGD(m.parameters(),lr=.02);before={k:v.clone() for k,v in m.state_dict().items()};yy=torch.tensor([[1,0,0],[0,0,0]])
 for _ in range(3):opt.zero_grad();dp,dq=m(p,q);loss=loss_rows(dp,dq,yy).mean();loss.backward();opt.step()
 assert any(not torch.equal(v,before[k]) for k,v in m.state_dict().items() if k.startswith('pair.'));assert any(not torch.equal(v,before[k]) for k,v in m.state_dict().items() if k.startswith('query.'));assert m.pair[0].weight.grad.abs().sum()>0 and m.query[0].weight.grad.abs().sum()>0
 s.save(s.OUT/'unit_tests.json',dict(parameters1330=True,masked_unknown_gradient_zero=True,multiple_same_person_positives_handled=True,no_positive_targets_no_match=True,dummy_assignment_one_to_one=True,zero_residual_exact_appearance_control=True,IoU_toy_output_exact_original=True,low_score_excluded_from_gallery_updates=True,causal_feature_row_and_column_permutation_invariance=True,no_match_can_reject_good_cosine=True,real_backprop_updates_both_heads=True,hidden_gradients_after_zero_final_warmup=True));print('ASSOCIATION UNIT TESTS PASS')
if __name__=='__main__':main()
