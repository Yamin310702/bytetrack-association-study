"""Fixed12epochs, no early stopping; one isolated process per seed."""
import study as s
import argparse,json,time,csv
import torch
from torch import nn

def main(seed):
    s.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);folder=s.folder(seed)
    if (folder/'summary.json').exists():print(seed,'completed;retained');return
    folder.mkdir(parents=True,exist_ok=True)
    scaler=json.loads((s.base.prior.source.OUT/'scaler.json').read_text())
    records=s.D.records('train');assert len(records)==240
    for r in s.D.inventory()['records']:assert s.digest(s.base.prior.source.OUT/r['path'])==r['sha256']
    torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
    model=s.JointModel(scaler['mean'],scaler['std']).train()
    opt=torch.optim.AdamW([dict(params=[p for p in model.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=model.head_parameters(),lr=1e-4)],weight_decay=1e-4)
    last=folder/'last.pt';prefix=[];start_epoch=0;history=[];elapsed=0.
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer'])
        gen.set_state(ck['shuffle_rng']);torch.set_rng_state(ck['torch_rng'])
        start_epoch=ck['epoch'];history=ck['history'];prefix=ck['prefix_checks'];elapsed=ck['seconds']
        print(seed,'resuming after',start_epoch,flush=True)
    else:
        initial=s.validation(model);history=[dict(epoch=0,**initial)]
        torch.save(dict(state_dict=model.state_dict(),epoch=0,seed=seed,plan=s.freeze()),s.checkpoint(seed,0))
    prior=s.V7/'results/models'/f'joint_s{seed}'
    old=json.loads((prior/'summary.json').read_text());start=time.perf_counter()
    for epoch in range(start_epoch+1,s.MAX_EPOCHS+1):
        totals=[0.,0.,0.]
        for step,index in enumerate(torch.randperm(len(records),generator=gen).tolist(),1):
            b=s.D.load(records[index]['path']);opt.zero_grad(set_to_none=True)
            out=model(b);loss,det,motion=model.objective(b,out);assert torch.isfinite(loss)
            loss.backward();norm=nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],10);assert torch.isfinite(norm);opt.step()
            for i,v in enumerate([loss,det,motion]):totals[i]+=float(v.detach())
            if seed==s.SEEDS[0] and epoch==1 and step==3:
                reference=torch.load(s.OUT/'deterministic_probe.pt',map_location='cpu',weights_only=False)['state_dict']
                assert all(torch.equal(v,reference[k]) for k,v in model.state_dict().items()),'Fresh-process deterministic replay mismatch'
                prefix.append(dict(epoch=1,steps=3,fresh_process_bitwise_replay=True))
        stats=s.validation(model)
        history.append(dict(epoch=epoch,train_joint=totals[0]/len(records),train_detection=totals[1]/len(records),train_motion=totals[2]/len(records),**stats))
        for which,e in [('final',old['epochs']),('best',old['best_epoch'])]:
            if epoch!=e or e==0:continue
            reference=torch.load(prior/f'{which}.pt',map_location='cpu',weights_only=False)['state_dict']
            unequal=[k for k,v in model.state_dict().items() if not torch.equal(v,reference[k])]
            prefix.append(dict(epoch=epoch,prior_checkpoint=which,all_model_tensors_bitwise_exact=not unequal,
                interpretation='Old4-thread vs new1-thread diagnostic, not expected exact; duration comparisons use only new fixed-runtime trajectories.',prior_sha256=s.digest(prior/f'{which}.pt')))
        if epoch in s.EPOCHS:torch.save(dict(state_dict=model.state_dict(),epoch=epoch,seed=seed,plan=s.freeze()),s.checkpoint(seed,epoch))
        s.write(folder/'epochs.csv',history)
        torch.save(dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,seed=seed,
            shuffle_rng=gen.get_state(),torch_rng=torch.get_rng_state(),history=history,prefix_checks=prefix,
            seconds=elapsed+time.perf_counter()-start),folder/'last.tmp.pt')
        (folder/'last.tmp.pt').replace(last)
        print(seed,'epoch',epoch,'val_joint',round(stats['validation_joint'],5),'val_RMSE',round(stats['endpoint_RMSE'],6),flush=True)
    assert history[-1]['epoch']==12 and prefix
    s.save(folder/'summary.json',dict(seed=seed,epochs=12,early_stopping=False,optimizer_updates=12*len(records),prefix_exactness=prefix,
        head_parameters=sum(p.numel() for p in model.head_parameters()),seconds=elapsed+time.perf_counter()-start,
        checkpoints={str(e):s.digest(s.checkpoint(seed,e)) for e in [0]+s.EPOCHS},
        final_validation=history[-1]))
    print(seed,'12 EPOCHS COMPLETE',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=s.SEEDS,required=True)
    main(parser.parse_args().seed)
