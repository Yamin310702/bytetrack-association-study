"""Fixed diagnostic classifiers, not tracker training or deployable decisions."""
from pathlib import Path
import json,pickle,csv,collections,warnings,time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score,average_precision_score
H=Path(__file__).resolve().parent;OUT=H/'results';ROOT=H.parent
def write(path,rows):
 if not rows:return
 with path.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(path,x):path.write_text(json.dumps(x,indent=2))
def label(r,task):
 if not r['allowed'] or not r['long_gap']:return None
 correct=r['category']=='strict_correct';wrong=r['anchor_wrong_person'];prior=r['category']=='same_person_wrong_prior';same=r['anchor_same_person'] and not r['recent_source_conflict']
 if task=='strict_long_vs_wrong_person':return 1 if correct else 0 if wrong else None
 if task=='same_person_prior_long':return 1 if correct else 0 if prior else None
 if task=='physical_identity_long':return 1 if same else 0 if wrong else None
 if task=='strict_action_long':return 1 if r['label']==1 else 0 if r['label']==0 else None
 raise ValueError(task)
def weights(rows,y):
 cc=collections.Counter((r['case'],int(v)) for r,v in zip(rows,y));nq=collections.Counter(v for (q,v) in cc);w=np.array([1/(cc[r['case'],int(v)]*nq[int(v)]) for r,v in zip(rows,y)],float);return w/w.mean()
def transform(rows,norm,feat):
 cm,cs,sm,ss=norm;xx=np.array([r['context'] for r in rows]);s=np.array([r['source'] for r in rows]);z=np.clip((xx-cm)/cs,-8,8)
 if feat=='legacy38':return z[:,:38]
 if feat=='current64':return z
 return np.concatenate([z,np.clip((s-sm)/ss,-8,8)],1)
def metrics(preds):
 y=np.array([r['label'] for r in preds]);s=np.array([r['score'] for r in preds]);both=len(set(y))==2;groups=collections.defaultdict(list)
 for r in preds:groups[r['case']].append(r)
 top=[]
 for rr in groups.values():
  pos=[r['score'] for r in rr if r['label']==1];neg=[r['score'] for r in rr if r['label']==0]
  if pos and neg:top.append(float(max(pos)>max(neg)))
 return dict(evaluated_edges=len(y),positive_edges=int(y.sum()),negative_edges=int((y==0).sum()),positive_prevalence=float(y.mean()) if len(y) else None,ROC_AUC=float(roc_auc_score(y,s)) if both else None,average_precision=float(average_precision_score(y,s)) if both else None,mixed_queries=len(top),top1_correct_queries=int(sum(top)),top1_pct=100*float(np.mean(top)) if top else None)
def bootstrap(preds):
 y=np.array([r['label'] for r in preds]);s=np.array([r['score'] for r in preds]);groups=sorted({r['scene'] for r in preds});idx=np.array([groups.index(r['scene']) for r in preds]);rng=np.random.default_rng(134);a=[];b=[]
 for _ in range(500):
  count=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups));w=count[idx]
  if not (w[y==1].sum()>0 and w[y==0].sum()>0):continue
  a.append(float(roc_auc_score(y,s,sample_weight=w)));b.append(float(average_precision_score(y,s,sample_weight=w)))
 return dict(scene_clusters=len(groups),valid_resamples=len(a),ROC_AUC_95=[float(x) for x in np.quantile(a,[.025,.975])] if a else None,AP_95=[float(x) for x in np.quantile(b,[.025,.975])] if b else None,conditional_on_fixed_OOF_scores=True)
def main():
 p=json.loads((OUT/'plan.json').read_text());assert not (OUT/'diagnostics_started.json').exists();save(OUT/'diagnostics_started.json',dict(tracker_modified=False,hyperparameter_search=False));natural=pickle.load(open(OUT/'natural_audit.pkl','rb'));natural=[r for r in natural if r['view']=='extended'];probe=pickle.load(open(OUT/'probe_audit.pkl','rb'));aux=pickle.load(open(ROOT/'conflict_rivalry_relink_v129/results/source_aux.pkl','rb'));scenes=[x['scene'] for x in p['inputs']];summaries=[];allpred=[];folds=[];coefs=[];configs=[]
 for task in p['tasks']:
  for feat in ['legacy38','current64','effective82']:
   for family in ['linear','RBF']:configs.append((task,'natural',feat,family))
 for family in ['linear','RBF']:configs.append(('physical_identity_long','augmented','effective82',family))
 norms={}
 for held in scenes:
  rr=[r for r in natural if r['scene']!=held and r['allowed']];x=np.array([r['context'] for r in rr]);s=np.concatenate([np.array([r['source'] for r in rr]),np.array([r['source'] for r in aux if r['scene']!=held])]);norms[held]=(x.mean(0),np.maximum(x.std(0),.05),s.mean(0),np.maximum(s.std(0),.05))
 for task,domain,feat,family in configs:
  testrows=[dict(r,diagnostic_label=label(r,task)) for r in natural if label(r,task) is not None];yall=np.array([r['diagnostic_label'] for r in testrows]);classscene={v:len({r['scene'] for r in testrows if r['diagnostic_label']==v}) for v in [0,1]};preds=[];possible=all(int((yall==v).sum())>=5 and classscene[v]>=2 for v in [0,1])
  if possible:
   for held in scenes:
    test=[r for r in testrows if r['scene']==held]
    if not test:continue
    if domain=='natural':train=[r for r in testrows if r['scene']!=held]
    else:
     train=[]
     for r in probe:
      if r['scene']==held or not r['long_gap'] or not r['allowed'] or r['label']<0:continue
      y=1 if r['label']==1 and r['anchor_same_person'] else 0 if r['label']==0 and r['anchor_wrong_person'] else None
      if y is not None:train.append(dict(r,diagnostic_label=y))
    yy=np.array([r['diagnostic_label'] for r in train]);assert held not in {r['scene'] for r in train}
    if len(set(yy))<2:folds.append(dict(task=task,domain=domain,features=feat,family=family,held_scene=held,status='training_class_missing',fit_edges=len(train),test_edges=len(test)));continue
    x=transform(train,norms[held],feat);xt=transform(test,norms[held],feat);model=LogisticRegression(C=1.,max_iter=2000,solver='lbfgs',random_state=134) if family=='linear' else SVC(C=1.,kernel='rbf',gamma='scale');model.fit(x,yy,sample_weight=weights(train,yy));score=model.decision_function(xt)
    for r,s in zip(test,score):preds.append(dict(task=task,domain=domain,features=feat,family=family,scene=held,frame=r['frame'],new_ID=r['new_ID'],old_ID=r['old_ID'],edge=r['edge'],case=r['case'],category=r['category'],label=int(r['diagnostic_label']),score=float(s)))
    folds.append(dict(task=task,domain=domain,features=feat,family=family,held_scene=held,status='OK',fit_edges=len(train),test_edges=len(test)))
    if family=='linear':coefs.append(dict(task=task,domain=domain,features=feat,held_scene=held,coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0])))
  m=metrics(preds);summaries.append(dict(task=task,domain=domain,features=feat,family=family,total_task_edges=len(testrows),overall_positive_edges=int((yall==1).sum()),overall_negative_edges=int((yall==0).sum()),class_video_counts=classscene,feasible=possible,**m));allpred+=preds;print('DIAGNOSTIC',task,domain,feat,family,'edges',len(preds),'AUC',m['ROC_AUC'],'AP',m['average_precision'],'rank',m['top1_correct_queries'],m['mixed_queries'],flush=True)
 write(OUT/'diagnostic_predictions.csv',allpred);write(OUT/'diagnostic_folds.csv',folds);save(OUT/'diagnostic_metrics.json',summaries);save(OUT/'linear_coefficients.json',coefs);cis=[]
 for task in p['tasks']:
  pp=[r for r in allpred if r['task']==task and r['domain']=='natural' and r['features']=='effective82' and r['family']=='linear']
  if pp and len({r['label'] for r in pp})==2:cis.append(dict(task=task,**bootstrap(pp)))
 save(OUT/'diagnostic_cluster_CI.json',cis);save(OUT/'diagnostics_complete.json',dict(configurations=len(configs),successful_folds=sum(r['status']=='OK' for r in folds),tracker_training=False,normalizers_fit_other_videos_only=True,no_model_selection=True))
if __name__=='__main__':main()
