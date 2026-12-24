"""Training-only local residual-reachability diagnostic, not new model selection."""
from pathlib import Path
import sys,json,pickle,collections,numpy as np,torch
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'memory_spacing_v119'));import common119 as c
from model95 import load
p=c.verify();assert not(OUT/'relink_capacity_complete.json').exists();data=ROOT/'overlap_memory_training_v117/results/natural.pkl';natural=pickle.load(data.open('rb'));training=json.loads((ROOT/'overlap_memory_training_v117/results/plan.json').read_text());teacher_files=[r for r in training['models'] if r['scene'] is None];c.save(OUT/'relink_capacity_plan.json',dict(scope='Read-only local teacher scores on635TRAINnaturalqueries using all3fullV95teachers. Fixed originalbiases. NotOOF/nativeaccuracy. Doesnotmodelalias/globalassignment/trajectorystate. BoundfromexistingMemoryNetcandidate+/-0.5andno-match+/-0.5 =>advantage/pair-orderchangeatmost1. No chosennewboundortraining.',data_sha256=c.sha(data),model_files=teacher_files,model115_sha256=c.sha(ROOT/'trainable_diverse_memory_v115/model115.py'),code_sha256=c.sha(H/'relink_capacity120.py'),no_protected_or_external_tuning=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);out=[];summary=[]
for spec in teacher_files:
 assert c.sha(spec['path'])==spec['sha256'];seed=spec['seed'];m,_=load(spec['path']);bias=training['biases'][str(seed)];count=collections.Counter()
 with torch.no_grad():
  for r in natural:
   count['queries']+=1;al=np.flatnonzero(r['allowed'])
   if not len(al):count['no_eligible_candidate_queries']+=1;continue
   s,n=m(torch.tensor(r['pair'])[None],torch.tensor(r['query'])[None]);s=s[0].numpy();n=float(n[0]);adv=s-n-bias;winner=int(al[np.argmax(adv[al])]);accepted=adv[winner]>0;label=int(r['labels'][winner]);count['local_accepts']+=int(accepted);count['local_accepts_known_positive' if label==1 else 'local_accepts_known_negative' if label==0 else 'local_accepts_unknown']+=int(accepted)
   if accepted and label==0 and adv[winner]>1+1e-6:count['known_negative_local_winner_advantage_above1']+=1
   for j in np.flatnonzero((r['labels']==1)&r['allowed']):
    rivals=al[al!=j];gap=float(s[rivals].max()-s[j]) if len(rivals) else None;no_match_block=bool(adv[j]<-1-1e-6);rank_block=bool(gap is not None and gap>1+1e-6);already=bool(accepted and winner==j);unreachable=bool(no_match_block or rank_block);count['verified_positive_candidates']+=1;count['positive_already_local_winner']+=int(already);count['positive_not_local_winner']+=int(not already);count['positive_beyond_local_1unit_bound']+=int(unreachable);count['positive_no_match_beyond1']+=int(no_match_block);count['positive_rank_beyond1']+=int(rank_block);out.append(dict(seed=seed,scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],old_ID=r['candidate_IDs'][j],teacher_positive_advantage=float(adv[j]),best_competitor_score_minus_true=gap,already_local_winner=already,no_match_bound_block=no_match_block,ranking_bound_block=rank_block,beyond_1unit_bound=unreachable))
 assert count['verified_positive_candidates']==35;summary.append(dict(seed=seed,**dict(count)))
c.save(OUT/'relink_capacity_cases.json',out);c.save(OUT/'relink_capacity_summary.json',summary);c.save(OUT/'relink_capacity_complete.json',dict(training_only=True,no_parameter_changes=True,local_diagnostic_not_native_performance=True,data_unchanged=c.sha(data)==json.loads((OUT/'relink_capacity_plan.json').read_text())['data_sha256']));print(json.dumps(summary,indent=2))
