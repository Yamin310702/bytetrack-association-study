"""Six new full joint runs; duration and data fixed across loss weights."""
import config_balance as c
import json,argparse,time
import torch
from torch import nn

def main(seed):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    scaler=json.loads((c.prior.base.prior.source.OUT/'scaler.json').read_text());records=c.D.records('train')
    for r in c.D.inventory()['records']:assert c.digest(c.prior.base.prior.source.OUT/r['path'])==r['sha256']
    for weight in [1,100]:
        folder=c.folder(seed,weight)
        if (folder/'summary.json').exists():continue
        folder.mkdir(parents=True,exist_ok=False)
        torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
        model=c.JointModel(scaler['mean'],scaler['std']).train()
        opt=torch.optim.AdamW([dict(params=[p for p in model.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=model.head_parameters(),lr=1e-4)],weight_decay=1e-4)
        history=[dict(epoch=0,**c.validation(model,weight))];start=time.perf_counter()
        for epoch in range(1,5):
            totals=[0.,0.,0.]
            for index in torch.randperm(len(records),generator=gen).tolist():
                b=c.D.load(records[index]['path']);opt.zero_grad(set_to_none=True)
                _,det,motion=model.objective(b,model(b));loss=det+weight*motion;assert torch.isfinite(loss)
                loss.backward();norm=nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],10);assert torch.isfinite(norm);opt.step()
                for i,v in enumerate([loss,det,motion]):totals[i]+=float(v.detach())
            stats=c.validation(model,weight)
            history.append(dict(epoch=epoch,train_objective=totals[0]/len(records),train_detection=totals[1]/len(records),train_motion=totals[2]/len(records),**stats))
            c.write(folder/'epochs.csv',history)
            print(seed,'lambda',weight,'epoch',epoch,'val_det',round(stats['validation_detection'],5),'RMSE',round(stats['endpoint_RMSE'],6),flush=True)
        path=c.checkpoint(seed,weight)
        torch.save(dict(state_dict=model.state_dict(),seed=seed,weight=weight,epoch=4,plan=c.freeze()),path)
        torch.save(opt.state_dict(),folder/'optimizer.pt')
        c.save(folder/'summary.json',dict(seed=seed,weight=weight,epochs=4,optimizer_updates=960,seconds=time.perf_counter()-start,
            head_parameters=sum(p.numel() for p in model.head_parameters()),checkpoint_sha256=c.digest(path),final_validation=stats,
            final_motion_output_nonzero=bool(torch.count_nonzero(model.residual_head[-1].weight)>0)))
    print(seed,'BOTH LOSS WEIGHTS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=c.SEEDS,required=True);main(a.parse_args().seed)
