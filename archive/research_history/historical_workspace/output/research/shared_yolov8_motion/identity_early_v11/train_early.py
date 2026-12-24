"""Same training budget per round; BCE early stopping; fixed inference policy."""
import config_early as c
import json,time,argparse,hashlib
from functools import lru_cache
import torch,numpy as np
from torch import nn
from torch.nn import functional as F

@lru_cache(maxsize=24)
def load_id(path):
    z=np.load(path);b={k:torch.from_numpy(z[k].copy()).float() for k in ['img','batch_idx','cls','bboxes','source_boxes','candidate_boxes','labels']};b['img']/=255
    return b

def validation(m,records):
    m.eval();det=0.;motion=0.;squared=0.;n=0;weighted=0.;plain=0.;correct=0;count=0
    with torch.no_grad():
        for r in c.D.records('validation'):
            b=c.D.load(r['path']);out=m(b);_,a,z=m.objective(b,out);det+=float(a);motion+=float(z);squared+=float((out['delta']-b['target']).square().sum());n+=len(b['target'])
        for r in records:
            b=load_id(r['path']);out=m.identity_forward(b)
            weighted+=float(F.binary_cross_entropy_with_logits(out['logits'],b['labels'],pos_weight=torch.tensor(c.POS_WEIGHT),reduction='sum'))
            plain+=float(F.binary_cross_entropy_with_logits(out['logits'],b['labels'],reduction='sum'))
            correct+=int(((out['logits']>=0)==b['labels'].bool()).sum());count+=len(b['labels'])
    m.train();return dict(validation_detection=det/len(c.D.records('validation')),validation_motion=motion/len(c.D.records('validation')),
        endpoint_RMSE=(squared/n)**.5,identity_BCE=plain/count,identity_weighted_BCE=weighted/count,identity_accuracy=correct/count,identity_pairs=count)

def exposure(records,indices):
    a=[records[i] for i in sorted(set(indices))]
    return dict(unique_image_pairs=len(a),unique_labelled_pairs=sum(r['pairs'] for r in a),source_identities=len({(r['scene'],g) for r in a for g in r['source_ids']}))

def main(seed):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    inventory=json.loads((c.OUT/'data_inventory.json').read_text());small=[r for r in inventory['records'] if r['partition']=='train' and r['origin']=='original'];large=[r for r in inventory['records'] if r['partition']=='train'];valid=[r for r in inventory['records'] if r['partition']=='validation']
    assert len(small)==99 and len(large)==297 and len(valid)==26
    for r in inventory['records']:assert c.digest(__import__('pathlib').Path(r['path']))==r['sha256']
    scaler=json.loads((c.previous.prior.prior.base.prior.source.OUT/'scaler.json').read_text());motions=c.D.records('train')
    for arm in c.ARMS:
        folder=c.folder(arm,seed)
        if (folder/'summary.json').exists():continue
        folder.mkdir(parents=True,exist_ok=False);pool=small if arm=='small_ES' else large
        torch.manual_seed(seed);ordergen=torch.Generator().manual_seed(seed);poolrng=np.random.default_rng(seed);rotation=[];cursor=0
        m=c.Unified(scaler['mean'],scaler['std']).train()
        optimizer=torch.optim.AdamW([dict(params=[p for p in m.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=m.head_parameters(),lr=1e-4),dict(params=m.identity_parameters(),lr=1e-3)],weight_decay=1e-4)
        initial=validation(m,valid);history=[dict(round=0,**initial)];seen=[];orders=[];coverage=[];best=float('inf');best_round=0;wait=0;start=time.perf_counter();prefix=False;best_exposure=None
        torch.save(dict(state_dict=m.state_dict(),seed=seed,arm=arm,round=0),folder/'round000.pt')
        for round_no in range(1,c.MAX_ROUNDS+1):
            if arm=='small_ES':sample=list(range(99))
            else:
                sample=[]
                while len(sample)<99:
                    if cursor>=len(rotation):rotation=poolrng.permutation(len(pool)).tolist();cursor=0
                    take=min(99-len(sample),len(rotation)-cursor);sample.extend(rotation[cursor:cursor+take]);cursor+=take
            tasks=[('motion',r) for r in motions]+[('identity',pool[i]) for i in sample]
            assert len(tasks)==339
            order=torch.randperm(339,generator=ordergen).tolist();orders.append(hashlib.sha256(json.dumps(order).encode()).hexdigest())
            totals=dict(detection=0.,motion=0.,identity=0.)
            for i in order:
                kind,r=tasks[i];optimizer.zero_grad(set_to_none=True)
                if kind=='motion':
                    b=c.D.load(r['path']);out=m(b);loss,det,motion=m.objective(b,out);totals['motion']+=float(motion.detach())
                else:
                    b=load_id(r['path']);out=m.identity_forward(b);det=m.detection_loss(b,out['detection']);identity=F.binary_cross_entropy_with_logits(out['logits'],b['labels'],pos_weight=torch.tensor(c.POS_WEIGHT));loss=det+identity;totals['identity']+=float(identity.detach())
                assert torch.isfinite(loss);loss.backward();norm=nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],10);assert torch.isfinite(norm);optimizer.step();totals['detection']+=float(det.detach())
            seen.extend(sample);covered=exposure(pool,seen);coverage.append(dict(round=round_no,**covered));stats=validation(m,valid)
            history.append(dict(round=round_no,train_detection=totals['detection']/339,train_motion=totals['motion']/240,train_identity=totals['identity']/99,**stats))
            path=folder/f'round{round_no:03d}.pt';torch.save(dict(state_dict=m.state_dict(),seed=seed,arm=arm,round=round_no,plan=c.freeze()),path)
            if arm=='small_ES' and round_no==2:
                old=torch.load(c.previous.checkpoint('identity',seed),map_location='cpu',weights_only=False)['state_dict']
                assert all(torch.equal(v,old[k]) for k,v in m.state_dict().items()),'Small-data first2rounds did not reproduce V10'
                prefix=True
            if stats['identity_BCE']<best-c.MIN_DELTA:
                best=stats['identity_BCE'];best_round=round_no;best_exposure=covered;wait=0
                __import__('shutil').copy2(path,folder/'best.pt')
            else:wait+=1
            c.write(folder/'epochs.csv',history);c.write(folder/'exposure.csv',coverage)
            c.save(folder/'progress.json',dict(round=round_no,best_round=best_round,wait=wait,best_BCE=best))
            print(seed,arm,'round',round_no,'BCE',round(stats['identity_BCE'],5),'best',best_round,'seen IDs',covered['source_identities'],flush=True)
            if wait>=c.PATIENCE:break
        c.save(folder/'summary.json',dict(seed=seed,arm=arm,rounds_run=round_no,best_round=best_round,best_BCE=best,initial_BCE=initial['identity_BCE'],trained_best_beats_initial_BCE=best<initial['identity_BCE'],
            updates=round_no*339,best_updates=best_round*339,best_exposure=best_exposure,final_exposure=coverage[-1],pool_image_pairs=len(pool),
            task_order_hashes=orders,small_round2_exact_V10=prefix if arm=='small_ES' else None,best_sha256=c.digest(folder/'best.pt'),
            last_sha256=c.digest(path),seconds=time.perf_counter()-start,selection='Minimum unweighted validation BCE among trained rounds only;no tracking/test checkpoint selection.'))
    print(seed,'BOTH EARLY-STOP ARMS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=c.SEEDS,required=True);main(a.parse_args().seed)
