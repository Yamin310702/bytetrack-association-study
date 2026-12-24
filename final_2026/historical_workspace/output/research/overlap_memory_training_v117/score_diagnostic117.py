"""Read-only: verify trained weights are used and why identical closed-loop outputs can occur."""
import common117 as c
import torch,numpy as np,pickle,json
from model115 import load
from batches115 import Batches
p=c.verify();assert(c.OUT/'decision.json').exists();natural=pickle.load((c.OUT/'natural.pkl').open('rb'));vectors,starts,_=c.parent.library();z=np.load(c.OUT/'observation_labels.npz');oldlock=json.loads((c.parent.OUT/'model_lock.json').read_text())['files'];newlock=json.loads((c.OUT/'model_lock.json').read_text())['files'];torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];examples=[]
for seed in p['seeds']:
 changes=[];advchanges=[];queries=0;readyqueries=0;eligiblepairs=0;readypairs=0;localchanges=0;signchanges=0;dpclip=[0,0];dnclip=[0,0];weightdiff=[]
 for scene in p['selection_scenes']:
  selected=[r for r in natural if r['scene']==scene and r['frame']<=p['selection_end'][scene]];old,_=load(next(r['path'] for r in oldlock if r['mode']=='corrupt' and r['seed']==seed and r['held_scene']==scene));new,_=load(next(r['path'] for r in newlock if r['seed']==seed and r['held_scene']==scene));weightdiff.append(sum(float((v-old.state_dict()[k]).double().square().sum()) for k,v in new.state_dict().items() if not k.startswith('teacher.')));batch=Batches(vectors,z['owners'],z['frames'],starts,selected,0)
  with torch.no_grad():
   for i in range(0,len(selected),16):
    subset=selected[i:i+16];t=batch.natural(subset);args={k:t[k] for k in ['pair','query','memory','meta','current','mask']};oo=old.components(**args);nn=new.components(**args);eligible=t['allowed']&t['pad'];ready=eligible&oo['ready'];rowready=ready.any(1);queries+=len(subset);readyqueries+=int(rowready.sum());eligiblepairs+=int(eligible.sum());readypairs+=int(ready.sum());delta=(nn['dp']-nn['dn'][:,None])-(oo['dp']-oo['dn'][:,None]);changes.extend(delta[ready].tolist());oa=oo['scores']-oo['no_match'][:,None]-old.bias;na=nn['scores']-nn['no_match'][:,None]-new.bias;advchanges.extend((na-oa)[eligible].tolist());signchanges+=int((((oa>0)!=(na>0))&eligible).sum())
    for j,r in enumerate(subset):
     def choice(x):
      if not eligible[j].any():return None
      adv=x[j].masked_fill(~eligible[j],-float('inf'));idx=int(adv.argmax());return r['candidate_IDs'][idx] if adv[idx]>0 else None
     b=choice(oa);n=choice(na)
     if b!=n:localchanges+=1;examples.append(dict(seed=seed,scene=scene,frame=r['frame'],new_ID=r['new_ID'],old_local_choice=b,new_local_choice=n))
    for m,r in enumerate([oo,nn]):dpclip[m]+=int(((r['dp'].abs()>=.4995)&ready).sum());dnclip[m]+=int(((r['dn'].abs()>=.4995)&rowready).sum())
 arr=np.asarray(changes);aa=np.asarray(advchanges);rows.append(dict(seed=seed,queries=queries,memory_ready_queries=readyqueries,eligible_pairs=eligiblepairs,memory_ready_pairs=readypairs,changed_ready_relative_residuals_gt_1e6=int((np.abs(arr)>1e-6).sum()),max_absolute_relative_residual_change=float(np.abs(arr).max(initial=0)),mean_absolute_relative_residual_change=float(np.abs(arr).mean()) if len(arr) else 0,max_absolute_eligible_advantage_change=float(np.abs(aa).max(initial=0)),candidate_admission_sign_changes=signchanges,local_top_or_no_match_changes=localchanges,old_new_candidate_residual_near_bound_counts=dpclip,old_new_no_match_residual_near_bound_counts=dnclip,new_vs_old_non_teacher_weight_L2=float(np.sqrt(sum(weightdiff))),weights_differ=True))
c.save(c.OUT/'score_diagnostic.json',dict(rows=rows,local_choice_changes=examples,no_tuning=True,interpretation='Local scores measured before canonical-ID alias/collision/global decoding. Different scores can preserve the same decisions. No GT labels are model inputs. Near-bound counts are diagnostic, not proof that saturation is the sole cause.'));print(json.dumps(rows,indent=2));c.verify()
