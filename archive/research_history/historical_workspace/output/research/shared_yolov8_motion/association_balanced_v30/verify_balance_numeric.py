from pathlib import Path
import json,csv,numpy as np
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'association_ranker_v29/results';assert int(np.__version__.split('.')[0])>=2
new=np.load(OUT/'query_predictions.npz');old=np.load(OLD/'query_predictions.npz');policy=json.loads((OUT/'balance_policy.json').read_text());rows=[]
for phase in ['train','validation']:
 for field in ['pair','query','prior','labels']:assert new[f'{phase}_{field}'].shape==old[f'{phase}_{field}'].shape and new[f'{phase}_{field}'].tobytes()==old[f'{phase}_{field}'].tobytes()
 labels=new[phase+'_labels'];pos=(labels==1).any(1);neg=(labels==0).any(1);cat=np.zeros(len(labels),int);cat[pos&neg]=1;cat[~pos]=2;keys=['easy_positive','mixed_identity','no_match'];w=np.array([policy['weights'][keys[i]] for i in cat])
 if phase=='train':
  for i,k in enumerate(keys):assert int((cat==i).sum())==policy['counts'][k];assert abs(policy['weights'][k]-len(labels)/(3*(cat==i).sum()))<1e-14
  assert abs(w.mean()-1)<1e-14
 for name,data in [('Uniform',old),('Balanced',new)]:
  for seed in [20261201,20261202,20261203]:
   score=data[f'{phase}_MLP_s{seed}_score'].astype(float);no=data[f'{phase}_MLP_s{seed}_no'].astype(float);den=logsumexp(np.concatenate([np.where(labels>=0,score,-np.inf),no[:,None]],1),axis=1);num=np.where(pos,logsumexp(np.where(labels==1,score,-np.inf),axis=1),no);loss=den-num;means=[float(loss[cat==i].mean()) for i in range(3)];weighted=float(np.mean(loss*w));macro=float(np.mean(means))
   if phase=='train':assert abs(weighted-macro)<1e-12
   rows.append(dict(phase=phase,model=name,seed=seed,CE=float(loss.mean()),macro_category_CE=macro,weighted_train_policy_CE=weighted,**{k+'_CE':v for k,v in zip(keys,means)}))
with (OUT/'common_objectives.csv').open('w',newline='') as h:wri=csv.DictWriter(h,fieldnames=list(rows[0]));wri.writeheader();wri.writerows(rows)
(OUT/'balance_numeric_checks.json').write_text(json.dumps(dict(numpy_version=np.__version__,old_new_query_tensors_and_labels_byte_exact=True,training_only_inverse_category_weights_exact=True,macro_weighted_training_objective_identity_verified_all6models=True,both_methods_scored_on_same_queries_and_weights=True),indent=2));print('INDEPENDENT CATEGORY OBJECTIVE CHECKS PASS')
