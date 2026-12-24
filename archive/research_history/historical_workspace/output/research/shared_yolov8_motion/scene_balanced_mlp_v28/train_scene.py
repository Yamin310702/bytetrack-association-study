import settings_scene as s
from network_five import PositionMLP
import torch,json,time,hashlib,argparse
from torch.nn import functional as F

def data(phase):
    xs=[];ys=[];kf=[];metadata=[]
    for r in json.loads((s.OUT/'data_inventory.json').read_text()):
        if r['phase']!=phase:continue
        path=s.OUT/r['path'];assert s.digest(path)==r['sha256']
        with s.np.load(path) as z:
            xs.append(torch.from_numpy(z['x'].copy()));ys.append(torch.from_numpy(z['y'].copy()));kf.append(torch.from_numpy(z['KF'].copy()));metadata.append(torch.from_numpy(z['meta'].copy()))
    return torch.cat(xs),torch.cat(ys),torch.cat(kf),torch.cat(metadata)
def scene_weights():
    weights=[];policy=json.loads((s.OUT/'scene_weights.json').read_text())['weights']
    for row in json.loads((s.OUT/'data_inventory.json').read_text()):
        if row['phase']=='train':weights.append(torch.full((row['examples'],),policy[row['scene']],dtype=torch.float32))
    return torch.cat(weights)
def balanced_loss(pred,target,weights):
    return (F.smooth_l1_loss(pred,target,beta=.1,reduction='none').mean(1)*weights).mean()
def metrics(model,x,y):
    with torch.no_grad():p=model(x);return dict(loss=float(F.smooth_l1_loss(p,y,beta=.1)),RMSE=float((p-y).square().sum(1).mean().sqrt()),MAE=float((p-y).abs().mean()))
def prepare():
    torch.set_num_threads(1);x,y,_,_=data('train');mean=x.double().mean(0);std=x.double().std(0,unbiased=False);std=torch.where(std<1e-6,torch.ones_like(std),std);scaler=dict(mean=mean.float().tolist(),std=std.float().tolist(),training_examples=len(x),train_only=True)
    s.save(s.OUT/'scaler.json',scaler);print('SCALER TRAIN ONLY',len(x))
def main(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);scaler=json.loads((s.OUT/'scaler.json').read_text());x,y,_,_=data('train');weights=scene_weights();vx,vy,_,_=data('validation');m=PositionMLP(scaler['mean'],scaler['std']);assert sum(p.numel() for p in m.parameters())==1666;opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);gen=torch.Generator().manual_seed(seed);folder=s.OUT/'models'/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():return
    start=time.perf_counter();initial={k:v.clone() for k,v in m.state_dict().items()};best=metrics(m,vx,vy);best_epoch=0;best_state=initial;stale=0;rows=[dict(epoch=0,train_loss='',**best)];orders=[];updates=0;gradients={}
    for epoch in range(1,81):
        order=torch.randperm(len(x),generator=gen);orders.append(hashlib.sha256(order.numpy().tobytes()).hexdigest());m.train();total=0.
        for idx in order.split(256):
            opt.zero_grad(set_to_none=True);pred=m(x[idx]);loss=balanced_loss(pred,y[idx],weights[idx]);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5);assert torch.isfinite(norm)
            if not gradients:
                for name,layer in m.net.named_children():
                    if isinstance(layer,torch.nn.Linear):gradients[name]=float(sum((p.grad.square().sum() for p in layer.parameters())).sqrt())
                assert all(v>0 for v in gradients.values())
            opt.step();updates+=1;total+=float(loss.detach())*len(idx)
        m.eval();val=metrics(m,vx,vy);rows.append(dict(epoch=epoch,train_loss=total/len(x),**val));s.write(folder/'epochs.csv',rows)
        if val['loss']<best['loss']-1e-6:best=val;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in m.state_dict().items()};stale=0
        else:stale+=1
        if epoch%5==0 or stale>=12:print(seed,'epoch',epoch,'val loss',round(val['loss'],6),'RMSE',round(val['RMSE'],6),'best',best_epoch,flush=True)
        if stale>=12:break
    changed=any(not torch.equal(best_state[k],initial[k]) for k in initial if k.startswith('net.'));assert best_epoch==0 or changed;m.load_state_dict(best_state);torch.save(dict(state_dict=m.state_dict(),scene_weights_sha256=s.digest(s.OUT/'scene_weights.json'),mean=scaler['mean'],std=scaler['std'],seed=seed,best_epoch=best_epoch,best_metrics=best,scaler_sha256=s.digest(s.OUT/'scaler.json')),folder/'best.pt')
    s.save(folder/'summary.json',dict(seed=seed,parameters=1666,best_epoch=best_epoch,epochs_run=epoch,optimizer_updates_executed=updates,selected_checkpoint_updates=best_epoch*((len(x)+255)//256),train_examples=len(x),validation_examples=len(vx),first_batch_gradients=gradients,selected_weights_changed=changed,validation_at_epoch0=rows[0],best_validation=best,scene_weights_sha256=s.digest(s.OUT/'scene_weights.json'),selection='Original unweighted validation SmoothL1 only;min_delta1e-6 patience12,max80;no tracking/evaluation selection',order_hashes=orders,checkpoint_sha256=s.digest(folder/'best.pt'),seconds=time.perf_counter()-start));print('TRAIN COMPLETE',seed,best_epoch,best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=s.SEEDS);a=p.parse_args();main(a.seed)
