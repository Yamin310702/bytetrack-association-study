import alpha_config as q
from train_modules import optim
import torch,json,time,hashlib,argparse

def validation(m,alpha):
    m.eval();det=0.;motion=0.;square=0.;rawsq=0.;zero=0.;n=0;rawsize=0.;effsize=0.
    with torch.no_grad():
        for r in q.source.D.records('validation'):
            b=q.source.D.load(r['path']);out=m(b);_,a,z=q.objective(m,b,out,alpha);raw=out['delta'];eff=raw if alpha==1 else alpha*raw
            det+=float(a);motion+=float(z);square+=float((eff-b['target']).square().sum());rawsq+=float((raw-b['target']).square().sum());zero+=float(b['target'].square().sum());rawsize+=float(raw.square().sum());effsize+=float(eff.square().sum());n+=len(raw)
    m.train();count=len(q.source.D.records('validation'));return dict(validation_joint=det/count+10*motion/count,validation_detection=det/count,validation_motion=motion/count,
        effective_endpoint_RMSE=(square/n)**.5,raw_endpoint_RMSE=(rawsq/n)**.5,KF_endpoint_RMSE=(zero/n)**.5,raw_output_RMS=(rawsize/n)**.5,effective_output_RMS=(effsize/n)**.5,objects=n)
def main(seed):
    plan=q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    records=q.source.D.records('train');scaler=json.loads((q.source.BASE.prior.source.OUT/'scaler.json').read_text());old=json.loads((q.source.path('joint',seed).parent/'summary.json').read_text());rows=[]
    for r in q.source.D.inventory()['records']:assert q.digest(q.source.BASE.prior.source.OUT/r['path'])==r['sha256']
    for alpha in [.25,.5]:
        folder=q.path(alpha,seed).parent
        if (folder/'summary.json').exists():rows.append(json.loads((folder/'summary.json').read_text()));continue
        folder.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed);m=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');opt=optim(m)
        initialdet=q.source.detector_hash(m);initialhead=q.source.head_hash(m);assert initialdet==old['initial_detector_sha256'] and initialhead==old['initial_motion_sha256']
        initial=validation(m,alpha);history=[dict(epoch=0,train_detection='',train_motion='',**initial)];orders=[];start=time.perf_counter();grad={}
        for epoch in range(1,4):
            order=torch.randperm(240,generator=gen).tolist();orders.append(hashlib.sha256(json.dumps(order).encode()).hexdigest());td=0.;tm=0.
            for step,i in enumerate(order):
                b=q.source.D.load(records[i]['path']);opt.zero_grad(set_to_none=True);out=m(b);loss,det,motion=q.objective(m,b,out,alpha);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10);assert torch.isfinite(norm)
                if epoch==1 and step==1:
                    grad={k:float(torch.stack([p.grad.square().sum() for p in pp if p.grad is not None]).sum().sqrt()) for k,pp in m.parameter_groups().items()};assert grad['backbone']>0 and grad['motion_head']>0
                opt.step();td+=float(det.detach());tm+=float(motion.detach())
            stats=validation(m,alpha);history.append(dict(epoch=epoch,train_detection=td/240,train_motion=tm/240,**stats));q.write(folder/'epochs.csv',history)
            print(seed,'train alpha',alpha,'epoch',epoch,'effective RMSE',round(stats['effective_endpoint_RMSE'],6),'raw RMS',round(stats['raw_output_RMS'],6),'effective RMS',round(stats['effective_output_RMS'],6),flush=True)
        assert orders==old['paired_order_hashes'];assert q.source.detector_hash(m)!=initialdet and q.source.head_hash(m)!=initialhead
        torch.save(dict(state_dict=m.state_dict(),seed=seed,train_alpha=alpha,epoch=3,alpha_in_training_loss=True),q.path(alpha,seed))
        summary=dict(seed=seed,alpha=alpha,epochs=3,updates=720,seconds=time.perf_counter()-start,initial=initial,final=stats,initial_detector_sha256=initialdet,initial_motion_sha256=initialhead,
            detector_sha256=q.source.detector_hash(m),motion_sha256=q.source.head_hash(m),paired_order_hashes=orders,step2_gradient_norms=grad,checkpoint_sha256=q.digest(q.path(alpha,seed)),alpha_in_loss=True)
        q.save(folder/'summary.json',summary);rows.append(summary)
    q.save(q.OUT/f'training_s{seed}.json',rows);print(seed,'BOTH SMALL-ALPHA TRAINING RUNS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=q.SEEDS,required=True);main(a.parse_args().seed)
