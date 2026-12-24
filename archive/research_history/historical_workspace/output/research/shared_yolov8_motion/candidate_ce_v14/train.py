"""Paired objective ablation; shared features frozen, differentiable new heads only."""
import ce_config as q
from ce_network import Matcher
import torch,numpy as np,json,csv,time
from torch.nn import functional as F

def tensors(groups):
    return [dict(pair=torch.tensor(g['pair'],dtype=torch.float32),query=torch.tensor(g['query'],dtype=torch.float32),base=torch.tensor(g['base'],dtype=torch.float32),target=torch.tensor(g['target'],dtype=torch.bool)) for g in groups]
def batch(rows):
    B=len(rows);M=max(len(r['base']) for r in rows);pair=torch.zeros(B,M,136);query=torch.stack([r['query'] for r in rows]);base=torch.zeros(B,M);mask=torch.zeros(B,M+1,dtype=torch.bool);target=torch.zeros_like(mask)
    for i,r in enumerate(rows):
        n=len(r['base']);pair[i,:n]=r['pair'];base[i,:n]=r['base'];mask[i,:n]=True;mask[i,-1]=True;target[i,:n]=r['target'][:-1];target[i,-1]=r['target'][-1]
    return pair,query,base,mask,target
def objective(m,rows,arm):
    p,qv,b,mask,target=batch(rows);logits=torch.cat((b+m.pair(p).squeeze(-1),m.hold(qv)),dim=1);safe=logits.masked_fill(~mask,-1e4)
    categorical=-torch.logsumexp(safe.log_softmax(1).masked_fill(~target,-1e4),dim=1)
    if arm=='CE':loss=categorical.mean()
    else:loss=((F.binary_cross_entropy_with_logits(logits,target.float(),reduction='none')*mask).sum(1)/mask.sum(1)).mean()
    with torch.no_grad():
        prob=safe.softmax(1);ent=-(prob*safe.log_softmax(1)).sum(1);pred=safe.argmax(1);correct=target.gather(1,pred[:,None])[:,0]
        nomatch=target[:,-1];hold=pred==safe.shape[1]-1
    return loss,dict(CE=float(categorical.detach().sum()),entropy=float(ent.sum()),correct=int(correct.sum()),n=len(rows),nomatch=int(nomatch.sum()),hold=int(hold.sum()),false_hold=int((hold&~nomatch).sum()),false_link=int((~hold&nomatch).sum()))
def validation(m,rows):
    m.eval();tot={k:0 for k in ['CE','entropy','correct','n','nomatch','hold','false_hold','false_link']}
    with torch.no_grad():
        for i in range(0,len(rows),64):
            _,s=objective(m,rows[i:i+64],'CE')
            for k,v in s.items():tot[k]+=v
    return dict(CE=tot['CE']/tot['n'],entropy=tot['entropy']/tot['n'],accuracy=tot['correct']/tot['n'],false_hold=tot['false_hold'],false_link=tot['false_link'],queries=tot['n'],nomatch=tot['nomatch'])
def main():
    q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    path=q.OUT/'groups.json';groups=json.loads(path.read_text());train=tensors([g for g in groups if g['partition']=='train']);val=tensors([g for g in groups if g['partition']=='validation']);assert train and val
    p=q.OUT/'training_plan.json';plan=dict(groups_sha256=q.digest(path),untrained_decoder_control='Same zero-initialized last layers;single shared function across seeds. Distinguish trained effects from optional-assignment decoder changes.',
        optimizer='AdamW .001 wd.0001;batch32,clip5',max_epochs=30,patience=5,seed_pairing='same initialization and epoch order for BCE/CE within each seed',selection='min validation categorical CE includingepoch0 fallback;no tracking-based checkpoint choice')
    if p.exists():assert json.loads(p.read_text())==plan
    else:q.save(p,plan)
    summaries=[]
    for seed in q.SEEDS:
        for arm in q.ARMS:
            folder=q.OUT/'models'/f'{arm}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
            torch.manual_seed(seed);m=Matcher();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);gen=torch.Generator().manual_seed(seed)
            initial=validation(m,val);best=initial['CE'];best_epoch=0;wait=0;history=[dict(epoch=0,train_loss='',**initial)];start=time.perf_counter();init={k:v.clone() for k,v in m.state_dict().items()}
            torch.save(dict(state_dict=init,arm=arm,seed=seed,epoch=0),folder/'initial.pt');torch.save(dict(state_dict=init,arm=arm,seed=seed,epoch=0),folder/'best.pt')
            if arm=='CE':
                paired=torch.load(q.OUT/'models'/f'BCE_s{seed}'/'initial.pt',map_location='cpu',weights_only=False)['state_dict']
                assert all(torch.equal(v,paired[k]) for k,v in init.items())
            for epoch in range(1,31):
                m.train();order=torch.randperm(len(train),generator=gen).tolist();total=0
                for i in range(0,len(order),32):
                    rows=[train[j] for j in order[i:i+32]];opt.zero_grad(set_to_none=True);loss,_=objective(m,rows,arm);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5);assert torch.isfinite(norm);opt.step();total+=float(loss.detach())*len(rows)
                stats=validation(m,val);history.append(dict(epoch=epoch,train_loss=total/len(train),**stats))
                if stats['CE']<best-.0001:
                    best=stats['CE'];best_epoch=epoch;wait=0;torch.save(dict(state_dict=m.state_dict(),seed=seed,arm=arm,epoch=epoch),folder/'best.pt')
                else:wait+=1
                q.write(folder/'epochs.csv',history);print(seed,arm,epoch,'CE',round(stats['CE'],4),'entropy',round(stats['entropy'],4),'best',best_epoch,flush=True)
                if wait>=5:break
            final=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['state_dict'];assert any(not torch.equal(init[k],final[k]) for k in init) or best_epoch==0
            result=dict(seed=seed,arm=arm,best_epoch=best_epoch,epochs_run=epoch,initial_CE=initial['CE'],best_CE=best,seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in m.parameters()),checkpoint_sha256=q.digest(folder/'best.pt'))
            q.save(folder/'summary.json',result);summaries.append(result)
    q.write(q.OUT/'training_summary.csv',summaries);q.save(q.OUT/'checkpoints_frozen.json',{f'{r["arm"]}_s{r["seed"]}':r['checkpoint_sha256'] for r in summaries});print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
