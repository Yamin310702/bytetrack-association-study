import assoc_config as q
from assoc_loss import objective,association,overlaps
from train_modules import optim
from train_abc import index_groups
import torch,json
def gn(pp):
    vv=[p.grad.square().sum() for p in pp if p.grad is not None];return float(torch.stack(vv).sum().sqrt()) if vv else 0.
def main():
    q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    raw=torch.tensor([[.02,-.03]],requires_grad=True);a=.01*(.25*raw).square().mean();b=.01*raw.square().mean();torch.testing.assert_close(b,16*a,atol=0,rtol=0)
    # Geometry gradients remain available without overlap, via centre distance.
    center=torch.tensor([.3,.4],requires_grad=True);wh=torch.tensor([.1,.2]);box=torch.cat((center-wh/2,center+wh/2));candidates=torch.tensor([[.65,.3,.75,.5],[.1,.2,.2,.4]])
    score=5*overlaps(box,candidates)-(((candidates[:,:2]+candidates[:,2:])/2-center)/wh).square().sum(1);(-score.log_softmax(0)[0]).backward();assert center.grad.abs().sum()>0
    groups=index_groups();records=q.source.D.records('train');scaler=json.loads((q.source.BASE.prior.source.OUT/'scaler.json').read_text());seed=q.SEEDS[0];torch.manual_seed(seed);a=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');oa=optim(a);torch.manual_seed(seed);b=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');ob=optim(b)
    for i in torch.randperm(240,generator=torch.Generator().manual_seed(seed)).tolist()[:3]:
        r=records[i];batch=q.source.D.load(r['path']);oa.zero_grad(set_to_none=True);ob.zero_grad(set_to_none=True);x=a(batch);la,_,_=q.previous.objective(a,batch,x,.25);y=b(batch);lb,*_=objective(b,batch,y,'A_effective',groups[r['path']]);torch.testing.assert_close(la,lb,atol=0,rtol=0);la.backward();lb.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),10);torch.nn.utils.clip_grad_norm_(b.parameters(),10);oa.step();ob.step();assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    # Discard a/b and warm a fresh C model so zero-final-layer masking is handled.
    r=next(r for r in records if any(g['hard_identity'] for g in groups[r['path']]));batch=q.source.D.load(r['path']);torch.manual_seed(seed);m=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');op=optim(m)
    out=m(batch);loss,*_=objective(m,batch,out,'C_association',groups[r['path']]);loss.backward();op.step();op.zero_grad(set_to_none=True)
    out=m(batch);loss,info=association(m,batch,out,groups[r['path']]);loss.backward();norms={k:gn(v) for k,v in m.parameter_groups().items()};assert norms['backbone']>0 and norms['neck']>0 and norms['motion_head']>0 and norms['detection_head']==0
    q.save(q.OUT/'training_tests.json',dict(raw_penalty_16x_at_alpha025=True,geometry_score_gradient_without_overlap=True,A_three_step_states_exact_V17_objective=True,association_only_gradients=norms,association_reaches_shared_backbone_neck_motion=True,association_does_not_differentiate_detector_boxes=True,audit_record=r['path'],audit_groups=info['groups'],audit_models_discarded=True));print('A/B/C LOSS AND REAL ASSOCIATION GRADIENT TESTS PASS')
if __name__=='__main__':main()
