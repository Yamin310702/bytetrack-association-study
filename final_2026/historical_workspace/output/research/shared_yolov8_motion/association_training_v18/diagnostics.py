"""Selected checkpoints and KF prior on fixed labelled queries, not rollout metrics."""
import assoc_config as q
from train_abc import index_groups,validation
from assoc_loss import overlaps
import torch,json,math
def query_stats(batch,raw,groups):
    rows=[]
    for g in groups:
        i=g['row'];wh=batch['previous_boxes'][i,2:]-batch['previous_boxes'][i,:2];kf=batch['kf_boxes'][i];center=(kf[:2]+kf[2:])/2+wh*.25*raw[i];pw=wh if g['gap']>1 else kf[2:]-kf[:2];pred=torch.cat((center-pw/2,center+pw/2));cand=torch.tensor(g['candidate_boxes']);target=torch.tensor(g['target']);score=5*overlaps(pred,cand)-(((cand[:,:2]+cand[:,2:])/2-center)/wh).square().sum(1);p=score.softmax(0);predicted=int(score.argmax());good=bool(target[predicted]>0);positive=target>0
        entropy=float(-(target[positive]*target[positive].log()).sum());ce=float(-(target*score.log_softmax(0)).sum());best=max(v for v,ok in zip(g['candidate_GT_IoU'],positive.tolist()) if ok);selected=g['candidate_GT_IoU'][predicted] if good else 0.
        rows.append(dict(record_path=g['record_path'],partition=g['partition'],scene=g['scene'],source_GT=g['source_GT'],stage=g['stage'],row=i,hard_identity=g['hard_identity'],same_person_duplicates=g['same_person_duplicates'],identity_correct=good,CE=ce,target_entropy=entropy,excess_CE=ce-entropy,GT_quality_gap=best-selected))
    return rows
def main():
    torch.set_num_threads(1);groups=index_groups();queryrows=[];stats=[]
    # KF-prior dataset difficulty: a different person in the pool is not proof the baseline errs.
    for part in ['train','validation']:
        rr=[]
        for r in q.source.D.records(part):
            b=q.source.D.load(r['path']);rr.extend(query_stats(b,torch.zeros_like(b['target']),groups[r['path']]))
        for row in rr:queryrows.append(dict(model='KF_prior',**row))
        stats.append(dict(model='KF_prior',partition=part,groups=len(rr),identity_wrong=sum(not x['identity_correct'] for x in rr),identity_accuracy=sum(x['identity_correct'] for x in rr)/len(rr),CE=sum(x['CE'] for x in rr)/len(rr),target_entropy=sum(x['target_entropy'] for x in rr)/len(rr),excess_CE=sum(x['excess_CE'] for x in rr)/len(rr),mean_GT_quality_gap=sum(x['GT_quality_gap'] for x in rr)/len(rr)))
    models=[]
    for arm in q.ARMS:
        for seed in q.SEEDS:
            m,_=q.source.load(q.path(arm,seed));m.eval().requires_grad_(False);rr=[]
            with torch.no_grad():
                for r in q.source.D.records('validation'):
                    b=q.source.D.load(r['path']);out=m(b);rr.extend(query_stats(b,out['delta'],groups[r['path']]))
            label=f'{arm}_s{seed}'
            for row in rr:queryrows.append(dict(model=label,**row))
            stats.append(dict(model=label,partition='validation',groups=len(rr),identity_wrong=sum(not x['identity_correct'] for x in rr),identity_accuracy=sum(x['identity_correct'] for x in rr)/len(rr),CE=sum(x['CE'] for x in rr)/len(rr),target_entropy=sum(x['target_entropy'] for x in rr)/len(rr),excess_CE=sum(x['excess_CE'] for x in rr)/len(rr),mean_GT_quality_gap=sum(x['GT_quality_gap'] for x in rr)/len(rr)))
            v=validation(m,arm,groups);models.append(dict(arm=arm,seed=seed,**v));print('Diagnostics',label,flush=True)
    q.write(q.OUT/'query_diagnostics.csv',queryrows);q.write(q.OUT/'query_summary.csv',stats);q.write(q.OUT/'motion_validation.csv',models);print('A/B/C DATA DIFFICULTY AND MODEL DIAGNOSTICS COMPLETE')
if __name__=='__main__':main()
