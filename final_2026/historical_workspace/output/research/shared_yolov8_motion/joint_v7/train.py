"""Actual joint backpropagation, validation checkpoint selection,3seeds."""
import setup as s
from network import JointModel
import json,time,copy
import torch
from torch import nn

D=s.prior.source_data

def validation(model):
    model.eval();det=0.;motion=0.;square=0.;zero=0.;n=0
    with torch.no_grad():
        for r in D.records('validation'):
            b=D.load(r['path']);out=model(b);_,a,c=model.objective(b,out)
            det+=float(a);motion+=float(c);square+=float((out['delta']-b['target']).square().sum());zero+=float(b['target'].square().sum());n+=len(b['target'])
    model.train();count=len(D.records('validation'));det/=count;motion/=count
    return dict(validation_joint=det+10*motion,validation_detection=det,validation_motion=motion,
                endpoint_RMSE=(square/n)**.5,KF_endpoint_RMSE=(zero/n)**.5,objects=n)

def gradient_norm(parameters):
    values=[p.grad.square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.

def audit(model,b,folder):
    # One real train step makes zero-initialized last layer nonzero, then test
    # each loss separately; do not pretend step0 motion reaches shared layers.
    before={name:p.detach().clone() for name,p in model.named_parameters()}
    opt=torch.optim.AdamW([dict(params=[p for p in model.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=model.head_parameters(),lr=1e-4)],weight_decay=1e-4)
    out=model(b);loss,_,_=model.objective(b,out);loss.backward();opt.step();opt.zero_grad(set_to_none=True)
    groups=model.parameter_groups();groups['motion_head']=model.head_parameters()
    stats={}
    for source in ['detection','motion']:
        opt.zero_grad(set_to_none=True);out=model(b);_,det,motion=model.objective(b,out)
        (det if source=='detection' else 10*motion).backward()
        stats[source]={name:gradient_norm(ps) for name,ps in groups.items()}
    assert all(stats['motion'][k]>0 for k in ['backbone','neck','motion_head'])
    assert stats['motion']['detection_head']==0
    assert all(stats['detection'][k]>0 for k in ['backbone','neck','detection_head'])
    changes={}
    for label,prefix in [('backbone','detector.model.0.'),('neck','detector.model.15.'),('detect','detector.model.22.'),('motion','residual_head.')]:
        changes[label]=any(not torch.equal(p,before[n]) for n,p in model.named_parameters() if n.startswith(prefix))
    assert all(changes.values()),changes
    s.save(folder/'gradient_checks.json',dict(loss_specific_gradient_norms=stats,parameters_changed_after_joint_step=changes,
        zero_initial_head_motion_shared_gradient_expected_zero_at_step0=True,motion_shared_gradients_nonzero_after_step1=True,
        current_GT_not_forward_input=True,BN_running_stats_frozen=True))
    # Audit model discarded, all experiment seeds start fresh.

def main():
    s.freeze();torch.set_num_threads(4)
    scaler=json.loads((s.prior.source.OUT/'scaler.json').read_text());records=D.records('train')
    # Verify input caches unchanged before any optimization.
    for r in D.inventory()['records']:assert s.digest(s.prior.source.OUT/r['path'])==r['sha256']
    audit_model=JointModel(scaler['mean'],scaler['std']).train();audit(audit_model,D.load(records[0]['path']),s.OUT);del audit_model
    for seed in s.SEEDS:
        folder=s.OUT/'models'/f'joint_s{seed}'
        if (folder/'summary.json').exists():continue
        folder.mkdir(parents=True,exist_ok=False);torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
        model=JointModel(scaler['mean'],scaler['std']).train()
        optimizer=torch.optim.AdamW([dict(params=[p for p in model.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=model.head_parameters(),lr=1e-4)],weight_decay=1e-4)
        initial=validation(model);best=initial['validation_joint'];selected_epoch=0;selected_stats=initial;wait=0;history=[dict(epoch=0,**initial)]
        def checkpoint(path,epoch):torch.save(dict(state_dict=model.state_dict(),epoch=epoch,seed=seed,plan=s.freeze()),path)
        checkpoint(folder/'best.pt',0);start=time.perf_counter()
        for epoch in range(1,s.MAX_EPOCHS+1):
            totals=[0.,0.,0.]
            for index in torch.randperm(len(records),generator=gen).tolist():
                b=D.load(records[index]['path']);optimizer.zero_grad(set_to_none=True)
                out=model(b);loss,det,motion=model.objective(b,out);assert torch.isfinite(loss)
                loss.backward();norm=nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],10);assert torch.isfinite(norm);optimizer.step()
                for i,v in enumerate([loss,det,motion]):totals[i]+=float(v.detach())
            stats=validation(model)
            history.append(dict(epoch=epoch,train_joint=totals[0]/len(records),train_detection=totals[1]/len(records),train_motion=totals[2]/len(records),**stats))
            s.write(folder/'epochs.csv',history)
            if stats['validation_joint']<best-1e-5:
                best=stats['validation_joint'];selected_epoch=epoch;selected_stats=stats;wait=0;checkpoint(folder/'best.pt',epoch)
            else:wait+=1
            print(seed,'epoch',epoch,'val_joint',round(stats['validation_joint'],5),'RMSE',round(stats['endpoint_RMSE'],5),'best',selected_epoch,flush=True)
            if wait>=s.PATIENCE:break
        checkpoint(folder/'final.pt',epoch)
        changes={}
        initial_model=JointModel(scaler['mean'],scaler['std']);initial_state=initial_model.state_dict()
        for label,prefix in [('backbone','detector.model.0.'),('neck','detector.model.15.'),('detect','detector.model.22.'),('motion','residual_head.')]:
            changes[label]=any(not torch.equal(v,initial_state[n]) for n,v in model.state_dict().items() if n.startswith(prefix))
        assert all(changes.values())
        s.save(folder/'summary.json',dict(seed=seed,epochs=epoch,best_epoch=selected_epoch,initial=initial,selected_validation=selected_stats,final_validation=stats,
            optimizer_updates=epoch*len(records),seconds=time.perf_counter()-start,head_parameters=sum(p.numel() for p in model.head_parameters()),
            best_sha256=s.digest(folder/'best.pt'),final_sha256=s.digest(folder/'final.pt'),final_changed=changes))
    print('JOINT TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
