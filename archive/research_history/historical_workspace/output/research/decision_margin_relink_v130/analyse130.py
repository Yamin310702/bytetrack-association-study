"""Report all regressions, target acceptance and correct-link collateral damage."""
import common130 as c
import torch,numpy as np,json,csv,pickle,collections
from model129 import load
from model95 import load as loadbase
def main():
 p=c.verify();rr=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rr};deltas=[];rules=[]
 for arm in p['modes']:
  failures={ref:[] for ref in ['V95','V129']}
  for ref in failures:
   for seed in p['seeds']:
    for seq in p['scenes']+['COMBINED_SEQ']:
     a=idx[f'{ref}_s{seed}',seq];b=idx[f'{arm}_s{seed}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(arm=arm,reference=ref,seed=seed,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
     if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures[ref].append(dict(seed=seed,scene=seq,delta=d))
  strict=all(next(r['delta_IDSW'] for r in deltas if r['arm']==arm and r['reference']==ref and r['seed']==p['primary_seed'] and r['sequence']=='COMBINED_SEQ')<0 for ref in failures);rules.append(dict(arm=arm,eligible=arm=='decision_margin',passes=arm=='decision_margin' and not any(failures.values()) and strict,strict_primary_IDSW_better_than_both=strict,failures=failures))
 selected='decision_margin' if next(r['passes'] for r in rules if r['arm']=='decision_margin') else None;c.write(c.OUT/'deltas.csv',deltas);c.save(c.OUT/'selection.json',dict(selected=selected,retain_original_V95=selected is None,rules=rules,not_independent_validation=True))
 examples=pickle.load(open(c.prior.OUT/'examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in examples if r['view']=='extended'};changes=[];audits=[];scores=[]
 for seq in p['scenes']:
  logs={a:json.loads((c.OUT/'actions'/a/f'{seq}.json').read_text()) for a in ['V129']+p['modes']}
  for seed in p['seeds']:
   baseline={(r['frame'],r['new_ID'],r['old_ID']) for r in logs['V129']['actions'] if r['seed']==seed}
   for arm,log in logs.items():
    actions={(r['frame'],r['new_ID'],r['old_ID']) for r in log['actions'] if r['seed']==seed};counts=collections.Counter()
    for f,n,o in actions:
     r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);counts[int(r['labels'][j])]+=1
    audits.append(dict(seed=seed,scene=seq,arm=arm,actions=len(actions),verified_correct=counts[1],known_unsafe=counts[0],unknown=counts[-1]))
    if arm!='V129':
     for change,keys in [('removed',baseline-actions),('added',actions-baseline)]:
      for f,n,o in sorted(keys):
       r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);changes.append(dict(seed=seed,scene=seq,arm=arm,change=change,frame=f,new_ID=n,old_ID=o,label=int(r['labels'][j]),reason=r['reasons'][j]))
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==seq));nets={'V129':load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==seq))[0]}
   for arm in p['modes']:nets[arm]=load(c.OUT/'models'/arm/f's{seed}'/f'{seq}.pt')[0]
   for fr in c.prior.records(seq):
    if fr['frame']>p['train_end'][seq]:break
    for q in fr['extended']:
     if not len(q['candidates']):continue
     r=lookup[seq,q['frame'],q['new_ID']]
     with torch.no_grad():s,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);a=s.numpy()[0]-float(no[0])-p['biases'][str(seed)]
     for arm,m in nets.items():
      with torch.no_grad():risk=m(torch.tensor(q['context']),torch.tensor(q['source'])).sigmoid().numpy()
      for j,cand in enumerate(q['candidates']):
       if not cand['allowed']:continue
       key=q['frame'],q['new_ID'],cand['old_ID'];accepted=key in {(z['frame'],z['new_ID'],z['old_ID']) for z in logs[arm]['actions'] if z['seed']==seed};scores.append(dict(arm=arm,seed=seed,scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],label=int(r['labels'][j]),reason=r['reasons'][j],risk_sigmoid=float(risk[j]),base_advantage=float(a[j]),penalty=float(4*risk[j]),adjusted_advantage=float(a[j]-4*risk[j]),accepted=accepted))
 c.write(c.OUT/'changed_actions.csv',changes);c.write(c.OUT/'action_audit.csv',audits);c.write(c.OUT/'candidate_scores.csv',scores)
 cases=[r for r in scores if (r['scene'],r['frame'],r['new_ID'],r['old_ID']) in [('MOT17-05-FRCNN',254,54,29),('MOT17-11-FRCNN',62,17,6)]];c.save(c.OUT/'key_cases.json',dict(cases=cases,wrong_link_rejections={a:sum(not r['accepted'] for r in cases if r['arm']==a and r['scene']=='MOT17-05-FRCNN') for a in ['V129']+p['modes']},correct_link_preserved={a:sum(r['accepted'] for r in cases if r['arm']==a and r['scene']=='MOT17-11-FRCNN') for a in ['V129']+p['modes']}))
 print('SELECTION',selected);print('KEY CASES',[(r['arm'],r['seed'],r['scene'],round(r['adjusted_advantage'],4),r['accepted']) for r in cases]);print('CHANGES',changes)
if __name__=='__main__':main()
