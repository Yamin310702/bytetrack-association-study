"""Additional frozen-plan descriptions: univariate scores and nearest other-video examples."""
import common134 as c
import pickle,collections,json
import numpy as np
from sklearn.metrics import roc_auc_score
def main():
 p=c.verify();rows=[r for r in pickle.load(open(c.OUT/'natural_audit.pkl','rb')) if r['view']=='extended'];aux=pickle.load(open(c.data.OUT/'source_aux.pkl','rb'));probes=pickle.load(open(c.OUT/'probe_audit.pkl','rb'));tasks={
 'correct_vs_wrong_person':lambda r:1 if r['category']=='strict_correct' else 0 if r['anchor_wrong_person'] else None,
 'correct_vs_wrong_prior':lambda r:1 if r['category']=='strict_correct' else 0 if r['category']=='same_person_wrong_prior' else None}
 univariate=[]
 for task,label in tasks.items():
  rr=[r for r in rows if r['allowed'] and r['long_gap'] and label(r) is not None];y=np.array([label(r) for r in rr]);x=np.array([r['context'] for r in rr])
  for j in range(64):univariate.append(dict(task=task,feature_index=j,positive_edges=int(y.sum()),negative_edges=int((y==0).sum()),AUC_higher_is_positive=float(roc_auc_score(y,x[:,j])),descriptive_not_OOF=True))
 c.write(c.OUT/'univariate_AUC.csv',univariate)
 near=[]
 for seq,f,n,old in [('MOT17-11-FRCNN',62,17,6),('MOT17-05-FRCNN',254,54,29)]:
  t=next(r for r in rows if (r['scene'],r['frame'],r['new_ID'],r['old_ID'])==(seq,f,n,old));nn=[r for r in rows if r['scene']!=seq and r['allowed']];x=np.array([r['context'] for r in nn]);s=np.concatenate([np.array([r['source'] for r in nn]),np.array([r['source'] for r in aux if r['scene']!=seq])]);cm=x.mean(0);cs=np.maximum(x.std(0),.05);sm=s.mean(0);ss=np.maximum(s.std(0),.05)
  def z(r):return np.r_[np.clip((r['context']-cm)/cs,-8,8),np.clip((r['source']-sm)/ss,-8,8)]
  tz=z(t)
  for domain,pool in [('natural',rows),('augmented',probes)]:
   rr=[r for r in pool if r['scene']!=seq and r['allowed'] and r['long_gap'] and r['label']>=0];ranks=sorted(((float(np.linalg.norm(z(r)-tz)),i) for i,r in enumerate(rr)))[:5]
   for rank,(distance,i) in enumerate(ranks,1):
    r=rr[i];near.append(dict(target_scene=seq,target_frame=f,target_new_ID=n,target_old_ID=old,domain=domain,rank=rank,distance=distance,scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],old_ID=r['old_ID'],label=r['label'],category=r.get('category',r['reason']),anchor_same_person=r['anchor_same_person'],anchor_wrong_person=r['anchor_wrong_person'],tail12_conflict=r['tail12_conflict']))
 c.write(c.OUT/'nearest_other_video.csv',near)
 # Shared source/target image references across natural and synthetic cohorts.
 nr={tuple([r['scene']]+list(ref)) for r in rows for ref in r['high_refs']+r['new_refs']};pr={tuple([r['scene']]+list(ref)) for r in probes for ref in r['high_refs']+r['new_refs']}
 c.save(c.OUT/'cohort_reference_overlap.json',dict(natural_unique_anchor_target_refs=len(nr),probe_unique_anchor_target_refs=len(pr),shared_refs=len(nr&pr),interpretation='Augmentation recycles TRAIN video images; it is not independent real occlusion evidence.'))
 c.save(c.OUT/'details_complete.json',dict(no_threshold_or_feature_selection=True))
 print('Additional descriptions complete')
if __name__=='__main__':main()
