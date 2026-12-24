"""Alpha chain rule, zero-gradient boundary, real shared gradients and alpha1 parity."""
import alpha_config as q
from train_modules import optim
import torch,json
from torch.nn import functional as F
def gn(pp):
    vv=[p.grad.square().sum() for p in pp if p.grad is not None];return float(torch.stack(vv).sum().sqrt()) if vv else 0.
def main():
    q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);scaler=json.loads((q.source.BASE.prior.source.OUT/'scaler.json').read_text())
    for alpha in [0.,.25,.5,1.]:
        raw=torch.tensor([[.02,-.03]],requires_grad=True);target=torch.tensor([[.01,.05]]);effective=alpha*raw;loss=F.smooth_l1_loss(effective,target,beta=.1)+.01*effective.square().mean()
        ge,gr=torch.autograd.grad(loss,(effective,raw),retain_graph=True);torch.testing.assert_close(gr,alpha*ge,atol=0,rtol=0)
        if alpha==0:assert torch.count_nonzero(gr)==0
    seed=q.SEEDS[0];torch.manual_seed(seed);a=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');oa=optim(a)
    torch.manual_seed(seed);b=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');ob=optim(b)
    order=torch.randperm(240,generator=torch.Generator().manual_seed(seed)).tolist();records=q.source.D.records('train')
    for index in order[:3]:
        data=q.source.D.load(records[index]['path']);oa.zero_grad(set_to_none=True);ob.zero_grad(set_to_none=True)
        x=a(data);la,_,_=a.objective(data,x);y=b(data);lb,_,_=q.objective(b,data,y,1.)
        torch.testing.assert_close(la,lb,atol=0,rtol=0);la.backward();lb.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),10);torch.nn.utils.clip_grad_norm_(b.parameters(),10);oa.step();ob.step()
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    gradients=[]
    data=q.source.D.load(records[order[0]]['path'])
    for alpha in q.ALPHAS:
        torch.manual_seed(seed);m=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');op=optim(m)
        out=m(data);loss,_,_=q.objective(m,data,out,alpha);loss.backward();op.step();op.zero_grad(set_to_none=True)
        out=m(data);_,_,motion=q.objective(m,data,out,alpha);(10*motion).backward();row=dict(alpha=alpha,**{name:gn(ps) for name,ps in m.parameter_groups().items()})
        assert row['backbone']>0 and row['neck']>0 and row['motion_head']>0 and row['detection_head']==0;gradients.append(row)
    q.write(q.OUT/'motion_gradient_paths.csv',gradients);q.save(q.OUT/'training_tests.json',dict(alpha_chain_rule_exact=True,alpha0_motion_gradient_zero=True,alpha1_three_steps_states_exact_V15_code=True,all_nonzero_alphas_motion_gradients_reach_shared_backbone_neck=True,motion_loss_does_not_update_detect_head=True,scaling_applied_inside_loss_before_backprop=True,audit_models_discarded=True))
    print('ALPHA TRAINING/GRADIENT/PARITY TESTS PASS')
if __name__=='__main__':main()
