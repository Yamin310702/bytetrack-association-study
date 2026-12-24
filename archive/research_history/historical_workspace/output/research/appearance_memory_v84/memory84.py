"""Causal GT-free memory; labels never imported here."""
import numpy as np,torch
from assignment import iou_matrix

def normalized(v):return v/max(float(np.linalg.norm(v)),1e-12)
def observe(t,d,v):
 if not hasattr(t,'appearance_bank'):t.appearance_bank={}
 events={e['track_id']:e for e in t.events if e['frame']==t.frame}
 for q in t.tracks:
  ev=events.get(q.id)
  if not q.confirmed or q.last_seen!=t.frame or ev is None or ev['stage'] not in ['high','confirmation']:continue
  k=ev['det_index'];vec=v[k];box=d[k,:4];w,h=box[2:]-box[:2]
  if d[k,4]<.6 or np.linalg.norm(vec)==0 or w<8 or h<16:continue
  others=[j for j in range(len(d)) if j!=k and d[j,4]>=.1];overlap=float(iou_matrix([box],d[others,:4]).max()) if others else 0.
  if overlap>.5:continue
  history=t.appearance_bank.get(q.id,[]);value=normalized(vec.copy())
  if history and float(value@normalized(np.mean([a['vector'] for a in history],axis=0)))<.6:continue
  if history and t.frame-history[-1]['frame']<3 and float(value@history[-1]['vector'])>=.95:continue
  entry=dict(frame=t.frame,vector=value,box=box.copy(),score=float(d[k,4]),overlap=overlap);history=history+[entry]
  if len(history)>8:history=history[:2]+history[-6:]
  t.appearance_bank[q.id]=history
 alive={q.id for q in t.tracks};t.appearance_bank={tid:rr for tid,rr in t.appearance_bank.items() if tid in alive}

def candidate_group(t,q,indices,d,v,pred):
 history=getattr(t,'appearance_bank',{}).get(q.id,[])
 if len(history)<2 or not indices:return None
 assert all(a['frame']<t.frame for a in history)
 wh=np.maximum(q.box[2:]-q.box[:2],1.);ref=pred[q.id];ctr=(ref[:2]+ref[2:])/2;slots=np.stack([a['vector'] for a in history]);rows=[]
 for k in indices:
  if np.linalg.norm(v[k])==0:continue
  box=d[k,:4];ratio=(box[2:]-box[:2])/wh
  if (ratio<.5).any() or (ratio>2).any():continue
  delta=((box[:2]+box[2:])/2-ctr)/wh;dist=float(np.linalg.norm(delta));ov=float(iou_matrix([ref],[box])[0,0])
  if ov<=0 and dist>3:continue
  score=float((slots@v[k]).max())+.25*ov-.05*dist;geo=np.array([ov,*delta,*np.log(ratio),d[k,4],(t.frame-q.last_seen)/t.fps,dist],np.float32);assert len(geo)==8;rows.append((score,k,geo))
 rows=sorted(rows,key=lambda x:(-x[0],x[1]))[:8]
 if not rows:return None
 return dict(memory=slots.astype(np.float32),quality=np.array([[a['score'],a['overlap'],(t.frame-a['frame'])/t.fps] for a in history],np.float32),candidates=np.stack([v[k] for _,k,g in rows]).astype(np.float32),geometry=np.stack([g for _,k,g in rows]),indices=[k for _,k,g in rows],history=history)

def policy(model,mode,stats):
 def call(t,stage,pool,indices,overlap,pred,d,v,reward,allowed):
  for i,q in enumerate(pool):
   if not q.confirmed or t.frame-q.last_seen-1<1:continue
   group=candidate_group(t,q,indices,d,v,pred)
   if group is None:stats['no_ready_memory']+=1;continue
   from net84 import tensors
   xx=tensors([group]);
   with torch.no_grad():logits=model(**xx,mode=mode)[0,:len(group['indices'])];scores=logits.sigmoid().numpy()
   for pos,k in enumerate(group['indices']):
    j=indices.index(k)
    if not allowed[i,j]:continue
    stats['eligible_edges']+=1;s=float(scores[pos]);other=max((float(z) for ii,z in enumerate(scores) if ii!=pos),default=0.)
    if s<=.2:allowed[i,j]=False;stats['negative_veto']+=1
    elif s>=.8 and s-other>=.05:reward[i,j]+=.25*float(torch.tanh(logits[pos]));stats['positive_boost']+=1
    else:stats['uncertain_unchanged']+=1
  return reward,allowed
 return call
