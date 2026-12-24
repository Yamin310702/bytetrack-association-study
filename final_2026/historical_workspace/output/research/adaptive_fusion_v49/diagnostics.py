"""Label-known static-query diagnostics; not tracking or independent identity accuracy."""
import common as c
import torch,numpy as np
from train import rows,pack
from model import load as fusion_load
from network import load as old_load

def main():
 p=c.prepare();torch.set_num_threads(1);rr=rows('validation');ds=pack(rr);results=[]
 for seed in p['seeds']:
  for arm in ['expanded_V31','fixed','adaptive']:
   m,_=old_load(c.ROOT/'shared_yolov8_motion/rollout_data_v31/results/models'/f's{seed}'/'best.pt') if arm=='expanded_V31' else fusion_load(c.OUT/'models'/arm/f's{seed}'/'best.pt')
   stats={k:[0,0] for k in ['all','positive','no_match','mixed','gap_positive']}
   with torch.no_grad():
    for a in range(0,len(rr),128):
     pp,qq,yy=[x[a:a+128] for x in ds];score,no=m(pp,qq)
     if arm=='expanded_V31':score+=torch.log(pp[...,0].clamp_min(1e-8)/.8)
     idx=torch.cat([score.masked_fill(yy<0,-1e9),no[:,None]],1).argmax(1)
     for i,j in enumerate(idx.tolist()):
      y=yy[i];pos=bool((y==1).any());good=(j==len(y) and not pos) or (j<len(y) and y[j]==1);subsets=['all','positive' if pos else 'no_match']
      if pos and (y==0).any():subsets.append('mixed')
      if pos and rr[a+i][3][3]>=1:subsets.append('gap_positive')
      for k in subsets:stats[k][0]+=int(good);stats[k][1]+=1
   for key,(correct,n) in stats.items():results.append(dict(seed=seed,arm=arm,subset=key,correct=correct,queries=n,accuracy=correct/n if n else None,known_label_candidates_only=True))
 c.write(c.OUT/'query_diagnostics.csv',results);print('STATIC DIAGNOSTICS COMPLETE',flush=True)
if __name__=='__main__':main()
