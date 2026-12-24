"""Same initialization/data/order/720updates; alter gradient paths only."""
import protocol as q
import torch,json,time,argparse,hashlib

def validation(m):return q.V8.validation(m)
def optim(m):
    groups=[]
    det=[p for p in m.detector.parameters() if p.requires_grad];head=[p for p in m.head_parameters() if p.requires_grad]
    if det:groups.append(dict(params=det,lr=1e-5))
    if head:groups.append(dict(params=head,lr=1e-4))
    return torch.optim.AdamW(groups,weight_decay=1e-4)
def main(seed):
    q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    scaler=json.loads((q.BASE.prior.source.OUT/'scaler.json').read_text());records=q.D.records('train');assert len(records)==240
    for r in q.D.inventory()['records']:assert q.digest(q.BASE.prior.source.OUT/r['path'])==r['sha256']
    paired=None;orders=None;summaries=[]
    for arm in q.ARMS:
        folder=q.path(arm,seed).parent
        if (folder/'summary.json').exists():summaries.append(json.loads((folder/'summary.json').read_text()));continue
        folder.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
        m=q.configure(q.JointModel(scaler['mean'],scaler['std']),arm);opt=optim(m);initial_det=q.detector_hash(m);initial_head=q.head_hash(m)
        if paired is None:paired=(initial_det,initial_head)
        else:assert paired==(initial_det,initial_head)
        initial=validation(m);history=[dict(epoch=0,train_detection='',train_motion='',**initial)];start=time.perf_counter();order_hashes=[];first_step={}
        for epoch in range(1,q.EPOCHS+1):
            totaldet=0.;totalmotion=0.;order=torch.randperm(len(records),generator=gen).tolist();order_hashes.append(hashlib.sha256(json.dumps(order).encode()).hexdigest())
            for step,i in enumerate(order):
                b=q.D.load(records[i]['path']);opt.zero_grad(set_to_none=True);out=m(b);_,det,motion=m.objective(b,out)
                loss=det if arm=='det_only' else 10*motion if arm=='frozen_motion' else det+10*motion
                assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],10);assert torch.isfinite(norm)
                if epoch==1 and step==1:
                    def gn(pp):return float(torch.stack([p.grad.square().sum() for p in pp if p.grad is not None]).sum().sqrt()) if any(p.grad is not None for p in pp) else 0.
                    first_step={k:gn(v) for k,v in m.parameter_groups().items()}
                    if arm=='det_only':assert first_step['motion_head']==0 and first_step['backbone']>0
                    if arm=='frozen_motion':assert first_step['backbone']==0 and first_step['motion_head']>0
                    if arm=='joint':assert first_step['backbone']>0 and first_step['motion_head']>0
                opt.step();totaldet+=float(det.detach());totalmotion+=float(motion.detach())
            stats=validation(m);history.append(dict(epoch=epoch,train_detection=totaldet/240,train_motion=totalmotion/240,**stats));q.write(folder/'epochs.csv',history)
            print(seed,arm,epoch,'det',round(stats['validation_detection'],4),'motionRMSE',round(stats['endpoint_RMSE'],5),flush=True)
        if orders is None:orders=order_hashes
        else:assert orders==order_hashes
        finaldet=q.detector_hash(m);finalhead=q.head_hash(m)
        assert (finaldet!=initial_det)==(arm!='frozen_motion');assert (finalhead!=initial_head)==(arm!='det_only')
        torch.save(dict(state_dict=m.state_dict(),seed=seed,arm=arm,epoch=q.EPOCHS),q.path(arm,seed))
        summary=dict(seed=seed,arm=arm,epochs=q.EPOCHS,updates=q.EPOCHS*240,seconds=time.perf_counter()-start,initial=initial,final=stats,
            detector_changed=finaldet!=initial_det,motion_changed=finalhead!=initial_head,initial_detector_sha256=initial_det,initial_motion_sha256=initial_head,detector_sha256=finaldet,motion_sha256=finalhead,
            checkpoint_sha256=q.digest(q.path(arm,seed)),paired_order_hashes=order_hashes,step2_gradient_norms=first_step,head_parameters=sum(p.numel() for p in m.head_parameters()))
        q.save(folder/'summary.json',summary);summaries.append(summary)
    q.save(q.OUT/f'training_seed{seed}.json',summaries);print(seed,'ALL THREE ARMS TRAINED',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=q.SEEDS,required=True);main(a.parse_args().seed)
