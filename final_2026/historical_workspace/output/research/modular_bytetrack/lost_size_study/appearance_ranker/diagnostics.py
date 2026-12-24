"""Held-out labeled-group score examples, not claims about closed-loop tracker transitions."""
import json
from pathlib import Path
import numpy as np
import torch,cv2
import common as a
from network import RankMLP,scorer


def main():
 torch.set_num_threads(2);seed=a.SEEDS[0];models={};examples={};metadata=a.read(a.OUT/'group_metadata.csv')
 with np.load(a.OUT/'groups.npz') as z:p,q,y,o,scenes,rows,frames=[z[k] for k in ['pair','query','labels','offsets','scenes','candidate_rows','frames']]
 for group,m in enumerate(metadata):
  scene=scenes[group]
  if scene not in models:
   ck=torch.load(a.MODELS/f'{scene}_s{seed}.pt',map_location='cpu',weights_only=True);net=RankMLP();net.load_state_dict(ck['state_dict']);sc={k:np.array(v,np.float32) for k,v in ck['scaler'].items()};models[scene]=scorer(net,sc)
  lo,hi=o[group:group+2];dp,dq=models[scene](p[None,lo:hi],q[group:group+1]);relative=np.log(np.maximum(p[lo:hi,0],1e-8))-np.log(.8)+dp[0]-dq[0];labels=y[lo:hi];cos=p[lo:hi,0];winner=int(np.argmax(relative));raw=int(np.argmax(cos))
  name=None
  if (labels==1).any() and relative[winner]>0 and labels[winner]==1 and cos.max()<=.8:name='learned_recovery'
  elif not (labels==1).any() and (labels==0).all() and relative.max()<=0:name='verified_no_match'
  elif not (labels==1).any() and (labels==0).all() and relative.max()>0:name='false_accept'
  if name is None or name in examples:continue
  example=dict(name=name,group_id=group,sequence=scene,frame=int(frames[group]),source_gt=int(m['source_gt']),rollout=m['rollout'],seed=seed,bias=0,query_no_match_residual=float(dq[0]),MLP_choice='no_match' if relative.max()<=0 else int(winner),cosine_choice='no_match' if cos.max()<=.8 else int(raw),candidates=[])
  for j,idx in enumerate(rows[lo:hi]):example['candidates'].append(dict(detection_row=int(idx),known_label=int(labels[j]),cosine=float(cos[j]),pair_residual=float(dp[0,j]),relative_score=float(relative[j])))
  examples[name]=example
  if len(examples)==3:break
 a.save(a.OUT/'heldout_score_examples.json',list(examples.values()))
 for example in examples.values():
  scene=example['sequence'];frame=example['frame'];info=json.loads((a.c.ARCHIVE/'split_info.json').read_text())[scene];original=info['first_original_frame']+frame-1;image=cv2.imread(str(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{original:06d}.jpg'));assert image is not None
  with np.load(a.SOURCE/'cache'/(scene+'.npz')) as z:boxes=z['boxes']
  panels=[]
  for i,c in enumerate(example['candidates'][:4]):
   box=boxes[c['detection_row'],:4];x1,y1=np.maximum(np.floor(box[:2]),0).astype(int);x2,y2=np.minimum(np.ceil(box[2:]),[image.shape[1],image.shape[0]]).astype(int);crop=image[y1:y2,x1:x2];assert crop.size
   h,w=crop.shape[:2];scale=min(270/w,290/h);v=cv2.resize(crop,(max(1,round(w*scale)),max(1,round(h*scale))));panel=np.full((445,310,3),247,np.uint8);x=(310-v.shape[1])//2;yy=150+(290-v.shape[0])//2;panel[yy:yy+v.shape[0],x:x+v.shape[1]]=v
   label='SAME' if c['known_label']==1 else 'OTHER' if c['known_label']==0 else 'UNKNOWN';lines=[f"Candidate {i} / {label}",f"cos={c['cosine']:.3f}  delta={c['pair_residual']:.3f}",f"no-match delta={example['query_no_match_residual']:.3f}",f"relative={c['relative_score']:.3f}",f"group {example['group_id']} / original {original}"]
   for j,line in enumerate(lines):cv2.putText(panel,line,(8,22+j*24),cv2.FONT_HERSHEY_SIMPLEX,.43,(35,60,70),1,cv2.LINE_AA)
   panels.append(panel)
  cv2.imwrite(str(a.OUT/(example['name']+'.jpg')),np.hstack(panels))
 print(json.dumps(list(examples.values()),indent=2))


if __name__=='__main__':main()
