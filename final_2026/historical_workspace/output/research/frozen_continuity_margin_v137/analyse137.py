import common137 as c
import json,csv,sys,importlib,pickle
import torch,numpy as np
from model137 import load
from model129 import load as loadwarm
from model95 import load as loadbase
def main():
 p=c.verify();torch.set_num_threads(1);rr=list(csv.DictReader(open(c.OUT/'tracking/final/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rr};deltas=[];rules=[]
 for mode in p['modes']:
  refs=list(p['references'])+(['frozen_person'] if mode!='frozen_person' else [])+(['continuity_refit'] if mode=='margin_protected' else [])
  for ref in refs:
   failures=[]
   for seed in p['seeds']:
    for seq in p['scenes']+['COMBINED_SEQ']:
     a=idx[f'{ref}_s{seed}',seq];b=idx[f'{mode}_s{seed}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(mode=mode,reference=ref,seed=seed,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
     if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=seed,sequence=seq,delta=d))
   strict=next(r for r in deltas if r['mode']==mode and r['reference']==ref and r['seed']==p['primary_seed'] and r['sequence']=='COMBINED_SEQ')['delta_IDSW']<0;rules.append(dict(mode=mode,reference=ref,passes=not failures and strict,noninferior_all_scene_seed=not failures,strict_primary_IDSW_lower=strict,failures=failures))
 eligible=[mode for mode in p['modes'] if all(next(r for r in rules if r['mode']==mode and r['reference']==ref)['passes'] for ref in ['V129','V133_distill','V135_split'])];order={'frozen_person':0,'margin_protected':1,'continuity_refit':2}
 selected=min(eligible,key=lambda mode:(int(idx[f'{mode}_s{p["primary_seed"]}','COMBINED_SEQ']['IDSW']),-min(r['delta_IDF1'] for r in deltas if r['mode']==mode and r['reference'] in ['V129','V133_distill','V135_split']),order[mode])) if eligible else None
 c.write(c.OUT/'deltas.csv',deltas);c.save(c.OUT/'selection.json',dict(selected=selected,eligible_modes=eligible,original_reference_retained=selected is None,primary_seed=p['primary_seed'],rules=rules,development_only=True,no_new_settings_after_results=True))
 labels=pickle.load(open(c.parent.OUT/'natural_examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in labels if r['view']=='extended'};scores=[];changes=[];cases=[]
 for seq in p['scenes']:
  logs={mode:json.loads((c.OUT/'actions'/('stage2' if mode=='frozen_person' else 'final')/mode/f'{seq}.json').read_text()) for mode in p['modes']};oldlogs=json.loads((c.parent.parent.OUT/'actions/V129'/f'{seq}.json').read_text())
  for seed in p['seeds']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==seq));warm,_=loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==seq));nets={mode:load(c.OUT/'models'/mode/f's{seed}'/f'{seq}.pt')[0] for mode in p['modes']};acts={mode:{(x['frame'],x['new_ID'],x['old_ID']) for x in log['actions'] if x['seed']==seed} for mode,log in logs.items()};oldacts={(x['frame'],x['new_ID'],x['old_ID']) for x in oldlogs['actions'] if x['seed']==seed}
   for mode in p['modes']:
    for typ,keys in [('added',acts[mode]-oldacts),('removed',oldacts-acts[mode])]:
     for f,n,o in sorted(keys):a=lookup[seq,f,n];j=a['candidate_IDs'].index(o);changes.append(dict(mode=mode,seed=seed,scene=seq,change=typ,frame=f,new_ID=n,old_ID=o,label=int(a['labels'][j]),reason=a['reasons'][j],identity_label=int(a['identity_labels'][j])))
   for fr in c.data.records(seq):
    if fr['frame']>p['train_end'][seq]:break
    for q in fr['extended']:
     if not q['candidates']:continue
     x=torch.tensor(q['context']);s=torch.tensor(q['source'])
     with torch.no_grad():sc,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);b=sc.numpy()[0]-float(no[0])-p['biases'][str(seed)];oldz=warm(x,s)
     for mode,m in nets.items():
      with torch.no_grad():identity=m.identity_logit(x).numpy();cont=m.continuity_logit(x,s).numpy();z=m(x,s);adv=b-4*z.sigmoid().numpy();oldadv=b-4*oldz.sigmoid().numpy()
      for j,can in enumerate(q['candidates']):
       if not can['allowed']:continue
       key=q['frame'],q['new_ID'],can['old_ID'];r=dict(mode=mode,seed=seed,scene=seq,frame=key[0],new_ID=key[1],old_ID=key[2],person_logit=float(identity[j]),continuity_logit=float(cont[j]),V129_continuity_logit=float(oldz[j]),base_advantage=float(b[j]),V129_advantage=float(oldadv[j]),final_advantage=float(adv[j]),accepted=key in acts[mode]);scores.append(r)
       if (seq,*key) in [('MOT17-11-FRCNN',62,17,6),('MOT17-05-FRCNN',254,54,29)]:cases.append(r)
 c.write(c.OUT/'changed_actions.csv',changes);c.write(c.OUT/'candidate_scores.csv',scores);c.save(c.OUT/'key_cases.json',cases);print('SELECTED',selected,flush=True)
 print('COMBINED',[(r['variant'],r['IDSW'],round(float(r['IDF1']),6),r['FN']) for r in rr if r['sequence']=='COMBINED_SEQ'],flush=True)
if __name__=='__main__':main()
