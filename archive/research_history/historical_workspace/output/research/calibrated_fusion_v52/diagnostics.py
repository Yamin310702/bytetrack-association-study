import common as c
import torch,numpy as np,json,csv
from model import load as base_load
from calibration import load
from train import read,pack

def main():
 p=c.prepare();torch.set_num_threads(1);rows=[]
 for e in p['base_groups']:
  if e['phase']=='validation':rows.extend(read(e['path']))
 pp,qq,yy=pack(rows);out=[]
 for mi in p['models']:
  for arm in ['V50','shared','separate']:
   m,_=base_load(mi['path']) if arm=='V50' else load(c.OUT/'models'/arm/f's{mi["seed"]}'/'best.pt');stats={k:[0,0] for k in ['all','positive','no_match','mixed','gap_positive']}
   with torch.no_grad():
    for a in range(0,len(rows),128):
     s,no=m(pp[a:a+128],qq[a:a+128]);y=yy[a:a+128];idx=torch.cat([s.masked_fill(y<0,-1e9),no[:,None]],1).argmax(1)
     for i,j in enumerate(idx.tolist()):
      label=y[i];pos=bool((label==1).any());correct=(j==len(label) and not pos) or (j<len(label) and label[j]==1);keys=['all','positive' if pos else 'no_match']
      if pos and (label==0).any():keys.append('mixed')
      if pos and rows[a+i][3][3]>=1:keys.append('gap_positive')
      for key in keys:stats[key][0]+=int(correct);stats[key][1]+=1
   for key,(correct,n) in stats.items():out.append(dict(seed=mi['seed'],arm=arm,subset=key,correct=correct,queries=n,accuracy=correct/n if n else None,known_label_choices_only=True))
 c.write(c.OUT/'query_diagnostics.csv',out)
 # Same-feature diagnostic on previously audited 6 events (3 unique situations), never a tracking intervention.
 details=json.loads((c.ROOT/'identity_failure_audit_v51/results/incoming_details.json').read_text());cases=[]
 for d in details:
  r=d['record']
  if r['method']!='hard_replay' or not r['clean_cross_person_proxy']:continue
  edge=next(a for a in d['edges'] if a['stage']==r['selected_stage'] and a['owner']==r['selected_owner'] and abs(a['reward']-r['selected_reward'])<1e-6);x=torch.tensor([[edge['pair_features']]],dtype=torch.float32);q=torch.tensor([edge['query_features']],dtype=torch.float32);mi=next(m for m in p['models'] if m['seed']==r['seed']);base,_=base_load(mi['path'])
  with torch.no_grad():s,n=base(x,q);old=float(s[0,0]-n[0]);assert abs(old-r['selected_reward'])<1e-4
  for arm in ['shared','separate']:
   model,_=load(c.OUT/'models'/arm/f's{r["seed"]}'/'best.pt')
   with torch.no_grad():s,no,alpha,m,a=model(x,q,True);new=float(s[0,0]-no[0])
   cases.append(dict(seed=r['seed'],sequence=r['sequence'],original_frame=r['original_frame'],prior_GT=r['prior_incoming_GT'],selected_GT=r['gt_id'],arm=arm,original_reward=old,calibrated_reward=new,local_edge_veto=new<=0,**model.values()))
 c.write(c.OUT/'same_feature_cases.csv',cases);print('DIAGNOSTICS COMPLETE',flush=True)
if __name__=='__main__':main()
