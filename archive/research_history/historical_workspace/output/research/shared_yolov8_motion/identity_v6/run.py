"""Frozen YOLO feature same-person verification, separate from recovery action."""
from pathlib import Path
import sys,json,csv,hashlib,copy,math
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'association_v5'))
import protocol as p
from collect import unique_owner
OUT=HERE/'results'
SEEDS=[20261201,20261202,20261203]
PARTS={'train':['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN'],
       'validation':['MOT17-09-FRCNN'],'evaluation':['MOT17-13-FRCNN']}
GAPS=[1,2,4,8,16,32]

def save(name,value):
    (OUT/name).parent.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False))
def rows(name,values):
    if not values:return
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
def load_data():
    inventory=[]; data={}; stats=[];queries={}
    for part,scenes in PARTS.items():
        x=[]; y=[]; meta=[];q=[]
        rng=np.random.default_rng(20261201)
        for scene in scenes:
            cache=p.OUT/'source_caches'/f'{scene}.npz'
            z=np.load(cache);boxes=z['boxes'];vectors=z['vectors'];offsets=z['offsets']
            gtpath=p.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2)
            by_frame={}; by_id={}; rejected=0; duplicate=0
            visibility={}
            for row in gt:
                if row[6]!=0 and row[7]==1:visibility[(int(row[0]),int(row[1]))]=float(row[8])
            for frame in range(1,len(offsets)):
                owned={}
                for i in range(int(offsets[frame-1]),int(offsets[frame])):
                    if boxes[i,4]<.1:continue
                    owner=unique_owner(boxes[i,:4],frame,gt)
                    if owner is None:rejected+=1;continue
                    if owner in owned:
                        duplicate+=1
                        if boxes[i,4]<=boxes[owned[owner],4]:continue
                    owned[owner]=i
                by_frame[frame]=owned
                for owner,i in owned.items():by_id.setdefault(owner,[]).append((frame,i))
            used=set();scene_pairs=0
            for owner,observations in sorted(by_id.items()):
                # Deterministic identity cap; no evaluation-score-dependent sampling.
                anchor_indices=np.unique(np.linspace(0,len(observations)-1,min(30,len(observations))).round().astype(int))
                for ai in anchor_indices:
                    frame,source=observations[ai]
                    for gap in GAPS:
                        targets=by_frame.get(frame+gap,{})
                        if owner not in targets:continue
                        positive=targets[owner];others=[i for g,i in targets.items() if g!=owner]
                        if not others:continue
                        sim=vectors[others]@vectors[source]
                        hard=others[int(np.argmax(sim))]
                        random_pool=[i for i in others if i!=hard]
                        chosen=[(positive,1,'positive'),(hard,0,'hard_negative')]
                        if random_pool:chosen.append((int(rng.choice(random_pool)),0,'random_negative'))
                        group=len(q)
                        q.append(dict(scene=scene,source_GT=owner,source=source,frame=frame,target_frame=frame+gap,gap=gap,
                                      candidates=list(targets.values()),candidate_GT=list(targets),positive=positive))
                        reverse={i:g for g,i in targets.items()}
                        for target,label,kind in chosen:
                            key=(scene,min(source,target),max(source,target))
                            if key in used:continue
                            used.add(key)
                            a,b=vectors[source],vectors[target]
                            x.append(np.r_[np.abs(a-b),a*b]);y.append(label)
                            meta.append(dict(scene=scene,source_GT=owner,target_GT=reverse[target],frame=frame,target_frame=frame+gap,
                                gap=gap,kind=kind,visibility=min(visibility.get((frame,owner),1),visibility.get((frame+gap,reverse[target]),1)),
                                cosine=float(a@b),source_index=source,target_index=target,group=group))
                            scene_pairs+=1
            inventory.append(dict(scene=scene,partition=part,cache_sha256=p.digest(cache),gt_sha256=p.digest(gtpath),
                                  frames=len(offsets)-1,usable_identities=len(by_id),usable_observations=sum(map(len,by_id.values())),
                                  unknown_detections_excluded=rejected,same_frame_duplicates_collapsed=duplicate,pairs=scene_pairs))
            queries[scene]=dict(vectors=vectors,queries=q if len(scenes)==1 else [a for a in q if a['scene']==scene])
        data[part]=dict(x=np.asarray(x,np.float32),y=np.asarray(y,np.float32),meta=meta,queries=q)
        rows(f'{part}_pairs.csv',meta)
        np.savez_compressed(OUT/f'{part}_pairs.npz',x=data[part]['x'],y=data[part]['y'])
        stats.append(dict(partition=part,pairs=len(y),positive=int(sum(y)),negative=len(y)-int(sum(y)),queries=len(q),
                          identities=len({(m['scene'],m['source_GT']) for m in meta})))
        print('DATA',stats[-1],flush=True)
    rows('inventory.csv',inventory);rows('data_summary.csv',stats)
    return data,queries,inventory

class PairMLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def auc(y,s):
    y=np.asarray(y,int);s=np.asarray(s)
    if y.min()==y.max():return None
    order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order]
    end=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
    tp=np.r_[0,np.cumsum(yy)[end]]/sum(y);fp=np.r_[0,np.cumsum(1-yy)[end]]/sum(1-y)
    return float(np.sum((tp[1:]+tp[:-1])*.5*np.diff(fp)))

def metric(y,s,t):
    pred=s>=t;y=y.astype(bool)
    tp=int((pred&y).sum());fp=int((pred&~y).sum());tn=int((~pred&~y).sum());fn=int((~pred&y).sum())
    return dict(threshold=float(t),pairs=len(y),TP=tp,FP=fp,TN=tn,FN=fn,
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),F1=2*tp/max(2*tp+fp+fn,1),
        accuracy=(tp+tn)/len(y),FPR=fp/max(fp+tn,1),AUC=auc(y,s))

def choose(y,s):
    # Exact validation-only candidates avoid a coarse grid disadvantaging
    # concentrated cosine scores. Group ties; accept score >= threshold.
    order=np.argsort(-s,kind='stable');yy=y[order];ss=s[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
    tp=np.cumsum(yy)[ends];fp=ends+1-tp;fn=y.sum()-tp
    f1=2*tp/np.maximum(2*tp+fp+fn,1);fpr=fp/max((1-y).sum(),1)
    index=max(range(len(ends)),key=lambda i:(f1[i],-fpr[i],ss[ends[i]]))
    return float(ss[ends[index]])

def scores(model,x,mean,std):
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(np.clip((x-mean)/std,-10,10)))).numpy()

def train(data,seed,mean,std):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=PairMLP();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    tx=torch.from_numpy(np.clip((data['train']['x']-mean)/std,-10,10));ty=torch.from_numpy(data['train']['y'])
    vx=torch.from_numpy(np.clip((data['validation']['x']-mean)/std,-10,10));vy=torch.from_numpy(data['validation']['y'])
    lossfun=nn.BCEWithLogitsLoss();history=[];best=float('inf');wait=0;best_epoch=0;state=None
    for epoch in range(101):
        if epoch:
            model.train()
            for indices in np.array_split(rng.permutation(len(tx)),math.ceil(len(tx)/256)):
                opt.zero_grad();loss=lossfun(model(tx[indices]),ty[indices]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        model.eval()
        with torch.no_grad():tl=float(lossfun(model(tx),ty));vl=float(lossfun(model(vx),vy))
        history.append(dict(seed=seed,epoch=epoch,train_BCE=tl,validation_BCE=vl))
        if vl<best-1e-5:
            best=vl;state=copy.deepcopy(model.state_dict());best_epoch=epoch;wait=0
        else:wait+=1
        if wait>=12:break
    model.load_state_dict(state);model.eval()
    file=OUT/f'pair_mlp_seed{seed}.pt'
    torch.save(dict(state_dict=state,mean=mean,std=std,seed=seed,best_epoch=best_epoch,detector_sha256=p.digest(p.WARM)),file)
    print('TRAIN',seed,'epochs',epoch,'best',best_epoch,'val_BCE',best,flush=True)
    return model,history,dict(seed=seed,epochs=epoch,best_epoch=best_epoch,validation_BCE=best,checkpoint_sha256=p.digest(file),parameters=sum(a.numel() for a in model.parameters()))

def retrieval(model,queries,scenes,mean,std):
    outcomes=[]
    for scene in scenes:
        vectors=queries[scene]['vectors']
        for q in queries[scene]['queries']:
            a=vectors[q['source']];b=vectors[q['candidates']]
            if model is None:s=b@a
            else:s=scores(model,np.c_[np.abs(a-b),a*b].astype(np.float32),mean,std)
            # Rank only; a positive is guaranteed present by dataset construction.
            pos=q['candidates'].index(q['positive']);best=int(np.argmax(s))
            rank=1+int((s>s[pos]).sum())
            outcomes.append(dict(scene=scene,frame=q['frame'],target_frame=q['target_frame'],gap=q['gap'],source_GT=q['source_GT'],
                chosen_GT=q['candidate_GT'][best],correct=best==pos,rank=rank,candidates=len(s),
                true_score=float(s[pos]),best_score=float(s[best])))
    return outcomes

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'summary.json').exists(),'Completed experiment preserved; choose a new folder for reruns.'
    torch.set_num_threads(4)
    plan=dict(task='Same-person binary verification and conditional candidate ranking, not tracking/recovery-action evaluation.',
        splits=PARTS,seeds=SEEDS,frame_scope='Reuse existing v5 cached first-half detections, frozen warm YOLOv8n320/P3 descriptors.',
        pair_selection='Anchor<=30perGT uniformly spaced; real gaps1,2,4,8,16,32. Require reliable detections for same GT at both times and another visible GT in target frame. One positive + cosine-hard negative + random other negative when available. Exact unordered pairs deduplicated.',
        labels='GT used offline only. unique valid marked class1 IoU>=.5, ignore-overlap/ambiguous excluded; highest detection confidence if multiple same GT in frame.',
        model='Symmetric [abs(a-b),a*b]128->64ReLU->16ReLU->1 logit; BCEWithLogitsLoss; sigmoid at inference.',
        optimization='AdamW lr.001,wd.001,batch256,clip5,max100epochs,patience12,valBCE checkpoint;3seeds. Train-only per-feature standardization,std floor.01,clip10.',
        baseline='Cosine similarity; each method uses exact unique validation scores to maximize validation F1, lower FPR then higher threshold tie breaks. Report fixed .5 separately.',
        ranking='Same target-frame full reliably labelled gallery, true candidate present. Conditional top1/MRR, no tracking or no-match claim.',
        caveats='All scenes previously examined. Scene-disjoint identities within this run, exploratory development only. Known-positive detection-conditioned pairs; not actual recovery distribution, prevalence artificial. Hard negatives use frozen cosine, may favour baseline on this deliberately difficult subset. No identity GT input, no motion/IoU inference features, no detector training, no OSNet.',
        detector_sha256=p.digest(p.WARM))
    save('plan.json',plan)
    data,queries,inventory=load_data()
    identity_sets={k:{(m['scene'],v) for m in d['meta'] for v in [m['source_GT'],m['target_GT']]} for k,d in data.items()}
    assert all(not identity_sets[a]&identity_sets[b] for a in data for b in data if a!=b)
    mean=data['train']['x'].mean(0);std=np.maximum(data['train']['x'].std(0),.01)
    save('normalizer.json',dict(mean=mean.tolist(),std=std.tolist()))
    measures=[];hist=[];training=[];ranking=[];buckets=[];prediction={};models=[]
    for name,seed,model in [('cosine',0,None)]+[('MLP',s,'train') for s in SEEDS]:
        if model is not None:
            model,h,s=train(data,seed,mean,std);hist+=h;training.append(s);models.append(model)
        all_scores={part:np.array([m['cosine'] for m in d['meta']]) if model is None else scores(model,d['x'],mean,std) for part,d in data.items()}
        t=choose(data['validation']['y'],all_scores['validation'])
        save(f'selection_{name}_{seed}.json',dict(threshold=t,source='validation F1 only',checkpoint_rule='validation BCE'))
        for part in ['validation','evaluation']:
            s=all_scores[part];y=data[part]['y']
            for rule,threshold in [('validation_F1',t),('fixed_0.5',.5)]:
                measures.append(dict(method=name,seed=seed,partition=part,rule=rule,**metric(y,s,threshold)))
            if part=='evaluation':
                prediction[f'{name}_{seed}']=s
                for gap in GAPS:
                    mask=np.array([m['gap']==gap for m in data[part]['meta']])
                    if mask.any():buckets.append(dict(method=name,seed=seed,group=f'gap_{gap}',**metric(y[mask],s[mask],t)))
                for kind in ['positive','hard_negative','random_negative']:
                    mask=np.array([m['kind']==kind for m in data[part]['meta']])
                    if mask.any():buckets.append(dict(method=name,seed=seed,group=kind,**metric(y[mask],s[mask],t)))
                rr=retrieval(model,queries,PARTS[part],mean,std)
                rows(f'ranking_{name}_{seed}.csv',rr)
                ranking.append(dict(method=name,seed=seed,queries=len(rr),top1=float(np.mean([r['correct'] for r in rr])),MRR=float(np.mean([1/r['rank'] for r in rr]))))
    rows('metrics.csv',measures);rows('epochs.csv',hist);rows('training.csv',training);rows('ranking.csv',ranking);rows('buckets.csv',buckets)
    np.savez_compressed(OUT/'evaluation_scores.npz',**prediction)
    # Genuine neural / symmetric input / label integrity tests.
    sample=data['train']['x'][:8];m=models[0]
    assert np.allclose(scores(m,sample,mean,std),scores(m,sample.copy(),mean,std))
    gradient_model=PairMLP();loss=nn.BCEWithLogitsLoss()(gradient_model(torch.from_numpy(sample)),torch.from_numpy(data['train']['y'][:8]));loss.backward()
    assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in gradient_model.parameters())
    assert any(float(a.grad.abs().sum())>0 for a in gradient_model.parameters())
    assert all((m['source_GT']==m['target_GT'])==bool(y) for d in data.values() for m,y in zip(d['meta'],d['y']))
    # Tie-aware AUC known answers.
    assert auc(np.array([0,1]),np.array([0.,1.]))==1 and auc(np.array([0,1]),np.array([.5,.5]))==.5
    save('checks.json',dict(scene_qualified_identity_disjoint=True,labels_match_GT_identity=True,unknown_excluded=True,
        true_backpropagation_finite_nonzero_gradients=True,symmetric_pair_features_by_construction=True,AUC_ties_verified=True,
        detector_unchanged=p.digest(p.WARM)==plan['detector_sha256'],three_seeds=True,tracking_metrics_not_claimed=True))
    save('summary.json',dict(training=training,metrics=measures,ranking=ranking,inventory=inventory))
    print('COMPLETE',OUT,flush=True)
if __name__=='__main__':main()
