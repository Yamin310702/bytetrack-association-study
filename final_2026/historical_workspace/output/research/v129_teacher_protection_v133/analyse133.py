"""All-seed metrics, actual target decisions and training-only teacher coverage."""
import common133 as c
import json,csv,pickle,collections
import numpy as np,torch
from model129 import load
from model95 import load as loadbase
def main():
 p=c.verify();rr=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rr};deltas=[];rules=[]
 for mode in ['V129_mask','V129_distill']:
  failures=[];requested=[]
  for seed in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    a=idx[f'V129_s{seed}',seq];b=idx[f'{mode}_s{seed}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(mode=mode,seed=seed,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
    if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=seed,scene=seq,delta=d))
    if d['FN']>0 or d['IDF1']< -1e-9:requested.append(dict(seed=seed,scene=seq,delta=d))
  strict=next(r['delta_IDSW'] for r in deltas if r['mode']==mode and r['seed']==p['primary_seed'] and r['sequence']=='COMBINED_SEQ')<0;rules.append(dict(mode=mode,passes=not failures and strict,FN_IDF1_only_pass=not requested,strict_primary_IDSW_lower=strict,failures=failures,FN_IDF1_failures=requested))
 good=[r for r in rules if r['passes']];selected=min(good,key=lambda r:(next(z['delta_IDSW'] for z in deltas if z['mode']==r['mode'] and z['seed']==p['primary_seed'] and z['sequence']=='COMBINED_SEQ'),-min(z['delta_IDF1'] for z in deltas if z['mode']==r['mode']),0 if r['mode']=='V129_mask' else 1))['mode'] if good else None;c.write(c.OUT/'deltas.csv',deltas);c.save(c.OUT/'selection.json',dict(selected=selected,original_reference_retained=selected is None,rules=rules,not_independent_validation=True))
 arms=['V129']+p['modes'];natural=pickle.load(open(c.data.OUT/'examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in natural if r['view']=='extended'};scores=[];cases=[];changes=[];audits=[]
 for seq in p['scenes']:
  logs={a:json.loads((c.OUT/'actions'/a/f'{seq}.json').read_text()) for a in arms}
  for seed in p['seeds']:
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==seq));nets={'V129':load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==seq))[0]}
   for mode in p['modes']:nets[mode]=load(c.OUT/'models'/mode/f's{seed}'/f'{seq}.pt')[0]
   acts={a:{(x['frame'],x['new_ID'],x['old_ID']) for x in log['actions'] if x['seed']==seed} for a,log in logs.items()}
   for mode in arms:
    counts=collections.Counter()
    for f,n,o in acts[mode]:
     r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);counts[int(r['labels'][j])]+=1
    audits.append(dict(mode=mode,seed=seed,scene=seq,actions=len(acts[mode]),verified_correct=counts[1],known_unsafe=counts[0],unknown=counts[-1]))
    if mode!='V129':
     for change,ss in [('added',acts[mode]-acts['V129']),('removed',acts['V129']-acts[mode])]:
      for f,n,o in sorted(ss):
       r=lookup[seq,f,n];j=r['candidate_IDs'].index(o);changes.append(dict(mode=mode,seed=seed,scene=seq,change=change,frame=f,new_ID=n,old_ID=o,label=int(r['labels'][j]),reason=r['reasons'][j]))
   for fr in c.data.records(seq):
    if fr['frame']>p['train_end'][seq]:break
    for q in fr['extended']:
     if not len(q['candidates']):continue
     with torch.no_grad():sc,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);a=sc.numpy()[0]-float(no[0])-p['biases'][str(seed)]
     for mode,m in nets.items():
      with torch.no_grad():pr=m(torch.tensor(q['context']),torch.tensor(q['source'])).sigmoid().numpy()
      for j,r in enumerate(q['candidates']):
       if not r['allowed']:continue
       key=q['frame'],q['new_ID'],r['old_ID'];row=dict(mode=mode,seed=seed,scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=r['old_ID'],risk_sigmoid=float(pr[j]),base_advantage=float(a[j]),adjusted_advantage=float(a[j]-4*pr[j]),accepted=key in acts[mode]);scores.append(row)
       if (seq,*key) in [('MOT17-11-FRCNN',62,17,6),('MOT17-05-FRCNN',254,54,29)]:cases.append(dict(row,actual_selected_old_IDs=[o for f,n,o in acts[mode] if (f,n)==(q['frame'],q['new_ID'])]))
 summary={a:dict(correct_f62_preserved=sum(r['accepted'] for r in cases if r['mode']==a and r['scene']=='MOT17-11-FRCNN'),wrong_f254_rejected=sum(not r['accepted'] for r in cases if r['mode']==a and r['scene']=='MOT17-05-FRCNN')) for a in arms};c.save(c.OUT/'key_cases.json',dict(cases=cases,summary=summary));c.write(c.OUT/'candidate_scores.csv',scores);c.write(c.OUT/'changed_actions.csv',changes);c.write(c.OUT/'action_audit.csv',audits)
 tc=[]
 for f in sorted((c.OUT/'teacher_targets').glob('*.json')):
  d=json.loads(f.read_text());counts=d['counts'];tc.append(dict(seed=d['seed'],held_scene=d['held_scene'],accepted=counts.get('accepted',0),verified_correct=counts.get('verified_correct',0),protected=counts.get('protected',0),long_protected=counts.get('long_protected',0),known_unsafe_excluded=counts.get('known_unsafe',0),unknown_excluded=counts.get('unknown',0)))
 c.write(c.OUT/'teacher_summary.csv',tc);print('SELECTED',selected);print('CASES',summary);print('SCORES',[(r['mode'],r['seed'],r['scene'],round(r['adjusted_advantage'],3),r['accepted']) for r in cases]);print('TEACHER',tc)
if __name__=='__main__':main()
