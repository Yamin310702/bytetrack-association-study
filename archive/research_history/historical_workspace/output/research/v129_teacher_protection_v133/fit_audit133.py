"""Descriptive fitting-point preservation audit, not new fitting or selection."""
import common133 as c
import torch,numpy as np,pickle,json
from model129 import load
from model95 import load as loadbase
from train129 import batch
def main():
 p=c.verify();rows=pickle.load(open(c.data.OUT/'examples.pkl','rb'))
 for i,r in enumerate(rows):r['row_index']=i
 out=[];torch.set_num_threads(1)
 for seed in p['seeds']:
  for held in p['scenes']:
   teacher=json.loads((c.OUT/'teacher_targets'/f's{seed}_{held}.json').read_text());actions={(r['scene'],r['frame'],r['new_ID']):r['old_ID'] for r in teacher['actions'] if r['protected']};fit=[r for r in rows if r['scene']!=held and r['view']=='extended'];base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held));warm,_=load(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==held));t=batch(fit,base,None,actions,p['biases'][str(seed)]);mask=t['protect'];assert int(mask.sum())==len(actions)
   with torch.no_grad():z0=warm(t['context'],t['source']);a0=t['scores']-t['no'][:,None]-p['biases'][str(seed)]-4*z0.sigmoid()
   assert bool((a0[mask]>0).all())
   for mode in p['modes']:
    m,_=load(c.OUT/'models'/mode/f's{seed}'/f'{held}.pt')
    with torch.no_grad():z=m(t['context'],t['source']);a=t['scores']-t['no'][:,None]-p['biases'][str(seed)]-4*z.sigmoid()
    out.append(dict(mode=mode,seed=seed,held_scene=held,verified_teacher_edges=int(mask.sum()),edges_still_above_no_match=int((a[mask]>0).sum()),risk_logit_MSE=float((z[mask]-z0[mask]).square().mean()),scope='training-only fitting points, not closed-loop action retention or independent cases'))
 c.write(c.OUT/'fit_preservation.csv',out);print('FITTINGPOINT AUDIT',[(m,round(float(np.mean([r['risk_logit_MSE'] for r in out if r['mode']==m])),4),sum(r['edges_still_above_no_match'] for r in out if r['mode']==m),sum(r['verified_teacher_edges'] for r in out if r['mode']==m)) for m in p['modes']])
if __name__=='__main__':main()
