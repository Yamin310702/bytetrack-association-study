"""Data-matched joint training; identity target is the only arm difference."""
import config_id as c
from unified import Unified
import json,argparse,time,hashlib
from functools import lru_cache
import torch,numpy as np
from torch import nn
from torch.nn import functional as F

@lru_cache(maxsize=24)
def load_id(path):
    z=np.load(c.OUT/path);b={k:torch.from_numpy(z[k].copy()).float() for k in ['img','batch_idx','cls','bboxes','source_boxes','candidate_boxes','labels']};b['img']/=255
    return b

def validation(m,records,posweight):
    m.eval();det=0.;motion=0.;square=0.;n=0
    with torch.no_grad():
        for r in c.D.records('validation'):
            b=c.D.load(r['path']);out=m(b);_,a,z=m.objective(b,out);det+=float(a);motion+=float(z);square+=float((out['delta']-b['target']).square().sum());n+=len(b['target'])
        sums=0.;correct=0;count=0
        for r in records:
            b=load_id(r['path']);out=m.identity_forward(b);loss=F.binary_cross_entropy_with_logits(out['logits'],b['labels'],pos_weight=posweight,reduction='sum')
            sums+=float(loss);correct+=int(((out['logits']>=0)==b['labels'].bool()).sum());count+=len(b['labels'])
    m.train();return dict(validation_detection=det/len(c.D.records('validation')),validation_motion=motion/len(c.D.records('validation')),
        endpoint_RMSE=(square/n)**.5,identity_BCE=sums/count,identity_accuracy_at_zero=correct/count,identity_pairs=count)

def main(seed):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    inventory=json.loads((c.OUT/'data_inventory.json').read_text());ids=[r for r in inventory['records'] if r['partition']=='train'];valid=[r for r in inventory['records'] if r['partition']=='validation']
    total=inventory['totals']['train'];pos=total['positive'];neg=total['labelled_pairs']-pos;posweight=torch.tensor(neg/pos)
    motions=c.D.records('train');tasks=[('motion',r) for r in motions]+[('identity',r) for r in ids]
    scaler=json.loads((c.prior.prior.base.prior.source.OUT/'scaler.json').read_text())
    for r in inventory['records']:assert c.digest(c.OUT/r['path'])==r['sha256']
    for arm in c.ARMS:
        folder=c.folder(arm,seed)
        if (folder/'summary.json').exists():continue
        folder.mkdir(parents=True,exist_ok=False);torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
        m=Unified(scaler['mean'],scaler['std']).train()
        if arm=='data_control':
            for p in m.identity_parameters():p.requires_grad_(False)
        optimizer=torch.optim.AdamW([dict(params=[p for p in m.detector.parameters() if p.requires_grad],lr=1e-5),dict(params=m.head_parameters(),lr=1e-4),
            dict(params=[p for p in m.identity_parameters() if p.requires_grad],lr=1e-3)],weight_decay=1e-4)
        history=[dict(epoch=0,**validation(m,valid,posweight))];orders=[];start=time.perf_counter()
        for epoch in range(1,c.EPOCHS+1):
            order=torch.randperm(len(tasks),generator=gen).tolist();orders.append(order);totals=dict(detection=0.,motion=0.,identity=0.)
            for index in order:
                kind,r=tasks[index];optimizer.zero_grad(set_to_none=True)
                if kind=='motion':
                    b=c.D.load(r['path']);out=m(b);loss,det,motion=m.objective(b,out);totals['motion']+=float(motion.detach())
                else:
                    b=load_id(r['path']);out=m.identity_forward(b);det=m.detection_loss(b,out['detection'])
                    identity=F.binary_cross_entropy_with_logits(out['logits'],b['labels'],pos_weight=posweight)
                    loss=det+(identity if arm=='identity' else 0);totals['identity']+=float(identity.detach())
                assert torch.isfinite(loss);loss.backward();norm=nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],10);assert torch.isfinite(norm);optimizer.step();totals['detection']+=float(det.detach())
            stats=validation(m,valid,posweight);history.append(dict(epoch=epoch,train_detection=totals['detection']/len(tasks),train_motion=totals['motion']/len(motions),train_identity=totals['identity']/len(ids),**stats));c.write(folder/'epochs.csv',history)
            print(seed,arm,'epoch',epoch,'id_BCE',round(stats['identity_BCE'],5),'motionRMSE',round(stats['endpoint_RMSE'],6),flush=True)
        torch.save(dict(state_dict=m.state_dict(),seed=seed,arm=arm,epoch=c.EPOCHS,plan=c.freeze()),c.checkpoint(arm,seed))
        c.save(folder/'summary.json',dict(seed=seed,arm=arm,epochs=c.EPOCHS,updates=c.EPOCHS*len(tasks),motion_updates=c.EPOCHS*len(motions),identity_image_updates=c.EPOCHS*len(ids),
            train_identity_pairs=total['labelled_pairs'],pos_weight=float(posweight),identity_head_parameters=sum(p.numel() for p in m.identity_parameters()),
            same_batch_order_sha256=hashlib.sha256(json.dumps(orders).encode()).hexdigest(),checkpoint_sha256=c.digest(c.checkpoint(arm,seed)),
            identity_output_nonzero=bool(torch.count_nonzero(m.identity_head[-1].weight)),seconds=time.perf_counter()-start,final_validation=stats))
    print(seed,'BOTH ARMS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=c.SEEDS,required=True);main(a.parse_args().seed)
