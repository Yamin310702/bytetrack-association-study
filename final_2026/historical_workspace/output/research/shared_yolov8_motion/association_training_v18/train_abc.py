import assoc_config as q
from assoc_loss import objective
from train_modules import optim
from collections import defaultdict
import torch,json,time,hashlib,argparse
def index_groups():
    g=defaultdict(list)
    for row in json.loads((q.OUT/'association_groups.json').read_text()):g[row['record_path']].append(row)
    return g
def validation(m,arm,groups):
    m.eval();det=0.;motion=0.;assocsum=0.;correct=0;nassoc=0;error=0.;rawsq=0.;effsq=0.;n=0
    with torch.no_grad():
        for r in q.source.D.records('validation'):
            b=q.source.D.load(r['path']);out=m(b);_,d,mm,aa,info=objective(m,b,out,arm,groups[r['path']]);det+=float(d);motion+=float(mm);assocsum+=info['loss_sum'];nassoc+=info['groups'];correct+=info['correct'];raw=out['delta'];eff=.25*raw;error+=float((eff-b['target']).square().sum());rawsq+=float(raw.square().sum());effsq+=float(eff.square().sum());n+=len(raw)
    m.train();return dict(validation_detection=det/56,validation_motion=motion/56,association_CE=assocsum/max(1,nassoc),association_accuracy=correct/max(1,nassoc),association_groups=nassoc,
        endpoint_RMSE=(error/n)**.5,raw_output_RMS=(rawsq/n)**.5,effective_output_RMS=(effsq/n)**.5)
def main(seed):
    plan=q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);groups=index_groups();data=json.loads((q.OUT/'data_checks.json').read_text());assert q.digest(q.OUT/'association_groups.json')==data['groups_sha256']
    scaler=json.loads((q.source.BASE.prior.source.OUT/'scaler.json').read_text());records=q.source.D.records('train');A=json.loads((q.path('A_effective',seed).parent/'summary.json').read_text());summaries=[]
    for arm in ['B_raw','C_association']:
        folder=q.path(arm,seed).parent
        if (folder/'summary.json').exists():summaries.append(json.loads((folder/'summary.json').read_text()));continue
        folder.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed);m=q.source.configure(q.source.JointModel(scaler['mean'],scaler['std']),'joint');op=optim(m)
        dh=q.source.detector_hash(m);hh=q.source.head_hash(m);assert dh==A['initial_detector_sha256'] and hh==A['initial_motion_sha256'];initial=validation(m,arm,groups);history=[dict(epoch=0,train_detection='',train_motion='',train_association='',**initial)];orders=[];start=time.perf_counter();assoc_seen=0
        for epoch in range(1,4):
            order=torch.randperm(240,generator=gen).tolist();orders.append(hashlib.sha256(json.dumps(order).encode()).hexdigest());td=0.;tm=0.;ta=0.
            for idx in order:
                r=records[idx];b=q.source.D.load(r['path']);op.zero_grad(set_to_none=True);out=m(b);loss,det,motion,assoc,info=objective(m,b,out,arm,groups[r['path']]);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),10);assert torch.isfinite(norm);op.step();td+=float(det.detach());tm+=float(motion.detach());ta+=float(assoc.detach());assoc_seen+=info['groups']
            stats=validation(m,arm,groups);history.append(dict(epoch=epoch,train_detection=td/240,train_motion=tm/240,train_association=ta/240,**stats));q.write(folder/'epochs.csv',history)
            print(seed,arm,epoch,'RMSE',round(stats['endpoint_RMSE'],6),'rawRMS',round(stats['raw_output_RMS'],5),'assocCE',round(stats['association_CE'],5),'assocACC',round(stats['association_accuracy'],4),flush=True)
        assert orders==A['paired_order_hashes'];assert q.source.detector_hash(m)!=dh and q.source.head_hash(m)!=hh
        torch.save(dict(state_dict=m.state_dict(),arm=arm,seed=seed,epoch=3,train_alpha=.25,raw_penalty=True,association_weight=.1 if arm=='C_association' else 0.),q.path(arm,seed))
        summary=dict(arm=arm,seed=seed,updates=720,epochs=3,seconds=time.perf_counter()-start,initial=initial,final=stats,initial_detector_sha256=dh,initial_motion_sha256=hh,detector_sha256=q.source.detector_hash(m),motion_sha256=q.source.head_hash(m),paired_order_hashes=orders,association_group_exposures=assoc_seen,association_used_for_gradients=arm=='C_association',checkpoint_sha256=q.digest(q.path(arm,seed)))
        q.save(folder/'summary.json',summary);summaries.append(summary)
    q.save(q.OUT/f'training_s{seed}.json',summaries);print(seed,'B/C TRAINING COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=q.SEEDS,required=True);main(a.parse_args().seed)
