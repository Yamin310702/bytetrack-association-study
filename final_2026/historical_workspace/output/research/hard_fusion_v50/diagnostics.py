import common as c
import json,numpy as np,torch
from model import load

def main():
 plan=c.prepare();torch.set_num_threads(1);rows=[]
 for e in plan['base_groups']:
  if e['phase']!='validation':continue
  with np.load(e['path']) as zz:z={k:zz[k] for k in zz.files}
  for i in range(len(z['query'])):
   a,b=z['offsets'][i:i+2];rows.append((z['pair'][a:b],z['query'][i],z['labels'][a:b],z['meta'][i]))
 from train import pack
 pp,qq,yy=pack(rows);results=[]
 for seed in plan['seeds']:
  for arm in ['V49','old_control','hard_replay']:
   path=c.V49/'results/models/adaptive'/f's{seed}'/'best.pt' if arm=='V49' else c.OUT/'models'/arm/f's{seed}'/'best.pt';m,_=load(path);stats={k:[0,0] for k in ['all','positive','no_match','mixed','gap_positive']}
   with torch.no_grad():
    for a in range(0,len(rows),128):
     p,q,y=pp[a:a+128],qq[a:a+128],yy[a:a+128];s,no=m(p,q);idx=torch.cat([s.masked_fill(y<0,-1e9),no[:,None]],1).argmax(1)
     for i,j in enumerate(idx.tolist()):
      label=y[i];pos=bool((label==1).any());good=(j==len(label) and not pos) or (j<len(label) and label[j]==1);keys=['all','positive' if pos else 'no_match']
      if pos and (label==0).any():keys.append('mixed')
      if pos and rows[a+i][3][3]>=1:keys.append('gap_positive')
      for key in keys:stats[key][0]+=int(good);stats[key][1]+=1
   for key,(correct,n) in stats.items():results.append(dict(seed=seed,arm=arm,subset=key,correct=correct,queries=n,accuracy=correct/n if n else None,known_label_choices_only=True))
 c.write(c.OUT/'query_diagnostics.csv',results);print('DIAGNOSTICS COMPLETE',flush=True)
if __name__=='__main__':main()
