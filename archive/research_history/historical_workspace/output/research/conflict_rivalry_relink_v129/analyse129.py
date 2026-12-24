"""All comparisons, causal-runtime score audit and no-regression selection."""
import common129 as c
import torch,numpy as np,csv,json,pickle,collections
from model95 import load as loadbase
from model129 import load,Adapter,Safety
def main():
 p=c.verify();rr=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rr};deltas=[];rules=[]
 for arm in p['strengths']:
  failures={ref:[] for ref in ['V95','V127']}
  for ref in failures:
   for seed in p['seeds']:
    for seq in p['scenes']+['COMBINED_SEQ']:
     a=idx[f'{ref}_s{seed}',seq];b=idx[f'{arm}_s{seed}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag']};deltas.append(dict(arm=arm,reference=ref,seed=seed,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
     if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures[ref].append(dict(seed=seed,scene=seq,delta=d))
  primary={ref:next(r for r in deltas if r['arm']==arm and r['reference']==ref and r['seed']==p['primary_seed'] and r['sequence']=='COMBINED_SEQ') for ref in failures};strict=all(r['delta_IDSW']<0 for r in primary.values());rules.append(dict(arm=arm,passes=not any(failures.values()) and strict,V95_only_no_regression=not failures['V95'],V127_only_no_regression=not failures['V127'],strict_primary_better_than_both=strict,failures=failures,primary_delta=primary))
 passed=[r for r in rules if r['passes']];selected=min(passed,key=lambda r:(r['primary_delta']['V95']['delta_IDSW'],-min(z['delta_IDF1'] for z in deltas if z['arm']==r['arm']),p['strengths'][r['arm']]))['arm'] if passed else None;c.write(c.OUT/'deltas.csv',deltas);c.save(c.OUT/'selection.json',dict(selected=selected,retain_original_V95=selected is None,rules=rules,not_independent_validation=True))
 rows=pickle.load(open(c.OUT/'examples.pkl','rb'));aux=pickle.load(open(c.OUT/'source_aux.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in rows if r['view']=='extended'};audits=[];changed=[];scores=[];mechanisms=[];source_metrics=[]
 for seed in p['seeds']:
  for seq in p['scenes']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==seq));risk,meta=load(c.OUT/'models'/f's{seed}'/f'{seq}.pt');torch.manual_seed(seed);initial=Safety(meta['norm']);assert all(torch.equal(risk.state_dict()[k],initial.state_dict()[k]) for k in ['cm','cs','sm','ss']);headchanges={name:max(float((risk.state_dict()[k]-initial.state_dict()[k]).abs().max()) for k in risk.state_dict() if k.startswith(name+'.')) for name in ['source','conflict','risk']};assert all(x>0 for x in headchanges.values())
   for fr in c.records(seq):
    if fr['frame']>p['train_end'][seq]:break
    for q in fr['extended']:
     if not len(q['candidates']):continue
     with torch.no_grad():sc,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);prob=risk(torch.tensor(q['context']),torch.tensor(q['source'])).sigmoid().numpy();sourceprob=risk.source_logit(torch.tensor(q['source'])).sigmoid().numpy()
     assert np.isfinite(prob).all();bias=p['biases'][str(seed)];adv=sc.numpy()[0]-float(no[0])-bias
     for arm,strength in p['strengths'].items():assert np.all(adv-4*strength*prob<=adv+1e-6)
     adapter=Adapter(base,risk,0);adapter.bind([q])
     with torch.no_grad():a,b=adapter(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
     assert torch.equal(a,sc) and torch.equal(b,no)
     r=lookup[seq,q['frame'],q['new_ID']]
     for j,cand in enumerate(q['candidates']):
      if not cand['allowed']:continue
      scores.append(dict(seed=seed,scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],label=int(r['labels'][j]),reason=r['reasons'][j],source_conflict_label=int(r['source_conflict'][j]),risk_probability=float(prob[j]),source_conflict_probability=float(sourceprob[j]),base_advantage=float(adv[j]),safe025_advantage=float(adv[j]-prob[j]),safe050_advantage=float(adv[j]-2*prob[j]),safe100_advantage=float(adv[j]-4*prob[j])))
   aval=[r for r in aux if r['scene']==seq and r['frame']<=p['train_end'][seq]]
   if aval:
    with torch.no_grad():pr=risk.source_logit(torch.tensor(np.array([r['source'] for r in aval]))).sigmoid().numpy()
    yy=np.array([r['label'] for r in aval]);source_metrics.append(dict(seed=seed,scene=seq,clean_count=int((yy==0).sum()),conflict_count=int((yy==1).sum()),TP=int(((pr>=.5)&(yy==1)).sum()),FN=int(((pr<.5)&(yy==1)).sum()),FP=int(((pr>=.5)&(yy==0)).sum()),TN=int(((pr<.5)&(yy==0)).sum()),threshold=.5))
   baseactions=json.loads((c.OUT/'actions/V127'/f'{seq}.json').read_text());bk={(r['frame'],r['new_ID'],r['old_ID']) for r in baseactions['actions'] if r['seed']==seed}
   for arm in ['V95','retention_2s','V127']+list(p['strengths']):
    aa=json.loads((c.OUT/'actions'/arm/f'{seq}.json').read_text());keys={(r['frame'],r['new_ID'],r['old_ID']) for r in aa['actions'] if r['seed']==seed};counts=collections.Counter()
    for f,n,o in keys:
     r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);counts[int(r['labels'][j])]+=1
    audits.append(dict(seed=seed,scene=seq,arm=arm,actions=len(keys),verified_correct=counts[1],known_unsafe=counts[0],unknown=counts[-1],collisions=sum(r['seed']==seed for r in aa['collisions'])))
    if arm in p['strengths']:
     for change,ss in [('added',keys-bk),('removed',bk-keys)]:
      for f,n,o in sorted(ss):
       r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);changed.append(dict(seed=seed,scene=seq,arm=arm,change=change,frame=f,new_ID=n,old_ID=o,label=int(r['labels'][j]),reason=r['reasons'][j]))
   mechanisms.append(dict(seed=seed,scene=seq,head_max_weight_changes=headchanges,normalization_frozen_after_fit=True,zero_strength_forward_exact=True,correction_never_increases_pair_score=True))
 c.write(c.OUT/'candidate_scores.csv',scores);c.write(c.OUT/'action_audit.csv',audits);c.write(c.OUT/'changed_actions.csv',changed);c.write(c.OUT/'source_classification.csv',source_metrics);c.save(c.OUT/'mechanism_checks.json',dict(checks=mechanisms))
 f254=[r for r in scores if r['scene']=='MOT17-05-FRCNN' and (r['frame'],r['new_ID'],r['old_ID'])==(254,54,29)];c.save(c.OUT/'key_case_scores.json',dict(f254=f254,changed_actions=changed))
 c.save(c.OUT/'data_interpretation.json',dict(unique_natural_queries=sum(r['view']=='extended' for r in rows),paired_views=len(rows),aux_clean_snapshots=sum(r['label']==0 for r in aux),aux_conflict_snapshots=sum(r['label']==1 for r in aux),conflict_scene_source_keys=len({(r['scene'],r['source_ID']) for r in aux if r['label']==1}),clean_scene_source_keys=len({(r['scene'],r['source_ID']) for r in aux if r['label']==0}),source_snapshots_not_independent_people=True))
 print('SELECTED',selected,'f254',[(r['seed'],r['risk_probability'],r['base_advantage'],r['safe100_advantage']) for r in f254]);print('CHANGED',changed)
if __name__=='__main__':main()
