"""Joint report of both frozen augmentation variants; no outcome-based retuning."""
import common132 as c
import json,csv,pickle,collections
import numpy as np,torch
from model129 import load
from model95 import load as loadbase
def main():
 p=c.verify();allrows=[];metrics={};configs={'V129':(c.strict.OUT,'V129'),'margin_control':(c.strict.OUT,'no_probe'),'strict_probes':(c.strict.OUT,'probe_trained'),'anchor_probes':(c.OUT,'probe_trained')}
 for arm,(root,name) in configs.items():
  rows=list(csv.DictReader(open(root/'tracking/train/metrics.csv')))
  for r in rows:
   if not r['variant'].startswith(name+'_s'):continue
   seed=int(r['variant'].rsplit('_s',1)[1]);metrics[arm,seed,r['sequence']]=r;allrows.append(dict(r,variant=arm,seed=seed))
 c.write(c.OUT/'joint_metrics.csv',allrows);rules=[];deltas=[]
 for arm in ['strict_probes','anchor_probes']:
  failures=[];requested=[]
  for seed in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    a=metrics['V129',seed,seq];b=metrics[arm,seed,seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(arm=arm,seed=seed,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
    if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=seed,scene=seq,delta=d))
    if d['FN']>0 or d['IDF1']< -1e-9:requested.append(dict(seed=seed,scene=seq,delta=d))
  strict=next(r['delta_IDSW'] for r in deltas if r['arm']==arm and r['seed']==p['primary_seed'] and r['sequence']=='COMBINED_SEQ')<0;rules.append(dict(arm=arm,passes=not failures and strict,FN_IDF1_only_pass=not requested,strict_primary_IDSW_lower=strict,failures=failures,FN_IDF1_failures=requested))
 c.write(c.OUT/'joint_deltas.csv',deltas);c.save(c.OUT/'selection.json',dict(selected=[r['arm'] for r in rules if r['passes']],rules=rules,original_V95_reference_retained=not any(r['passes'] for r in rules),not_independent_validation=True))
 natural=pickle.load(open(c.data.OUT/'examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in natural if r['view']=='extended'};scores=[];changes=[];cases=[]
 for seq in p['scenes']:
  logs={arm:json.loads((root/'actions'/name/f'{seq}.json').read_text()) for arm,(root,name) in configs.items()}
  for seed in p['seeds']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==seq));nets={'V129':load(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==seq))[0],'margin_control':load(c.control.OUT/'models/decision_margin'/f's{seed}'/f'{seq}.pt')[0],'strict_probes':load(c.strict.OUT/'models/probe_trained'/f's{seed}'/f'{seq}.pt')[0],'anchor_probes':load(c.OUT/'models/probe_trained'/f's{seed}'/f'{seq}.pt')[0]};acts={arm:{(r['frame'],r['new_ID'],r['old_ID']) for r in log['actions'] if r['seed']==seed} for arm,log in logs.items()}
   for arm in ['strict_probes','anchor_probes']:
    for change,ss in [('added',acts[arm]-acts['V129']),('removed',acts['V129']-acts[arm])]:
     for f,n,o in sorted(ss):
      r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);changes.append(dict(arm=arm,seed=seed,scene=seq,change=change,frame=f,new_ID=n,old_ID=o,label=int(r['labels'][j]),reason=r['reasons'][j]))
   for fr in c.data.records(seq):
    if fr['frame']>p['train_end'][seq]:break
    for q in fr['extended']:
     if not len(q['candidates']):continue
     with torch.no_grad():s,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);a=s.numpy()[0]-float(no[0])-p['biases'][str(seed)]
     for arm,m in nets.items():
      with torch.no_grad():risk=m(torch.tensor(q['context']),torch.tensor(q['source'])).sigmoid().numpy()
      for j,r in enumerate(q['candidates']):
       if not r['allowed']:continue
       key=q['frame'],q['new_ID'],r['old_ID'];row=dict(arm=arm,seed=seed,scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=r['old_ID'],risk_sigmoid=float(risk[j]),base_advantage=float(a[j]),adjusted_advantage=float(a[j]-4*risk[j]),accepted=key in acts[arm]);scores.append(row)
       if (seq,*key) in [('MOT17-11-FRCNN',62,17,6),('MOT17-05-FRCNN',254,54,29)]:cases.append(dict(row,actual_selected_old_IDs=[o for f,n,o in acts[arm] if (f,n)==(q['frame'],q['new_ID'])]))
 c.write(c.OUT/'candidate_scores.csv',scores);c.write(c.OUT/'changed_actions.csv',changes);summary={arm:dict(correct_f62_preserved=sum(r['accepted'] for r in cases if r['arm']==arm and r['scene']=='MOT17-11-FRCNN'),wrong_f254_rejected=sum(not r['accepted'] for r in cases if r['arm']==arm and r['scene']=='MOT17-05-FRCNN')) for arm in configs};c.save(c.OUT/'key_cases.json',dict(cases=cases,summary=summary));print('CASE SUMMARY',summary);print('SELECTION',[(r['arm'],r['passes'],r['FN_IDF1_only_pass']) for r in rules]);print('CASES',[(r['arm'],r['seed'],r['scene'],round(r['adjusted_advantage'],3),r['accepted']) for r in cases])
if __name__=='__main__':main()
