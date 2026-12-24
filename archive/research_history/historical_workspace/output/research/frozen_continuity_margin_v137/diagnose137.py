"""Training-fit margin diagnostics only; no refitting or checkpoint choice."""
import common137 as c
import torch,pickle,json,numpy as np
from model137 import load
from model129 import load as loadwarm
from model95 import load as loadbase
from train135 import makebatch
def main():
 p=c.verify();torch.set_num_threads(1);rows=pickle.load(open(c.parent.OUT/'natural_examples.pkl','rb'));out=[]
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held));warm,_=loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==held));fit=[r for r in rows if r['scene']!=held and r['view']=='extended'];aa=makebatch(fit,base,{},p['biases'][str(seed)])
   with torch.no_grad():target=aa['scores']-aa['no'][:,None]-p['biases'][str(seed)]-4*warm(aa['context'],aa['source']).sigmoid();mask=aa['allowed']&(aa['labels']==1)&(target>0)
   for mode in p['modes']:
    m,_=load(c.OUT/'models'/mode/f's{seed}'/f'{held}.pt')
    with torch.no_grad():adv=aa['scores']-aa['no'][:,None]-p['biases'][str(seed)]-4*m(aa['context'],aa['source']).sigmoid();violation=target[mask]-adv[mask]
    out.append(dict(mode=mode,seed=seed,held_scene=held,verified_positive_teacher_edges=int(mask.sum()),below_teacher_margin=int((violation>1e-7).sum()),mean_margin_shortfall=float(torch.relu(violation).mean()),positive_teacher_became_nonpositive=int((adv[mask]<=0).sum()),minimum_final_advantage=float(adv[mask].min()),minimum_teacher_advantage=float(target[mask].min()),held_scene_excluded_from_diagnostic_inputs=True))
 c.write(c.OUT/'fit_protection.csv',out);summary=[]
 for seed in p['seeds']:
  a=[r for r in out if r['mode']=='continuity_refit' and r['seed']==seed];b=[r for r in out if r['mode']=='margin_protected' and r['seed']==seed];summary.append(dict(seed=seed,control_repeated_fit_margin_violations=sum(r['below_teacher_margin'] for r in a),protected_repeated_fit_margin_violations=sum(r['below_teacher_margin'] for r in b),control_repeated_fit_zero_crossings=sum(r['positive_teacher_became_nonpositive'] for r in a),protected_repeated_fit_zero_crossings=sum(r['positive_teacher_became_nonpositive'] for r in b),counts_repeat_examples_across_folds=True))
 c.save(c.OUT/'fit_protection_summary.json',summary);print(summary,flush=True)
if __name__=='__main__':main()
