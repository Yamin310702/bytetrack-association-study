"""Training-free appearance-free offline baseline, NOT the AFLink network."""
import numpy as np
from features import assign

def endpoint(track,fps,end):
 f=track[:,0];anchor=f[-1] if end else f[0];use=track[f>=anchor-fps] if end else track[f<=anchor+fps];use=use[-5:] if end else use[:5]
 if len(use)<3:return None
 t=use[:,0];c=use[:,2:4]+use[:,4:6]/2;z=t-t.mean();den=float(z@z)
 if den<=0:return None
 velocity=(z[:,None]*c).sum(0)/den
 row=track[-1] if end else track[0]
 return row[2:4]+row[4:6]/2,row[4:6].copy(),velocity

def offline_link(rows,fps,radius,max_gap_seconds=1.,margin=.1):
 rows=np.asarray(rows,float).reshape(-1,10);out=rows.copy()
 if radius is None:return out,[],dict(candidates=0,guarded_candidates=0,tracklets=len(set(rows[:,1])))
 ids=sorted(set(rows[:,1].astype(int)));tracks={tid:rows[rows[:,1]==tid][np.argsort(rows[rows[:,1]==tid,0],kind='stable')] for tid in ids};K=len(ids)
 R=np.zeros((K,K));allowed=np.zeros((K,K),bool);details={};heads={tid:tid for tid in ids}
 starts={tid:endpoint(x,fps,False) for tid,x in tracks.items()};ends={tid:endpoint(x,fps,True) for tid,x in tracks.items()}
 for i,a in enumerate(ids):
  if ends[a] is None:continue
  ca,wa,va=ends[a]
  for jj,b in enumerate(ids):
   if starts[b] is None:continue
   dt=float(tracks[b][0,0]-tracks[a][-1,0]);gap=dt-1
   if dt<=0 or gap>max_gap_seconds*fps:continue
   cb,wb,vb=starts[b]
   if np.any(wa<=0) or np.any(wb<=0) or np.any(wb/wa<.5) or np.any(wb/wa>2.):continue
   scale=np.maximum((wa+wb)/2,1.)
   forward=float(np.linalg.norm((ca+dt*va-cb)/scale));backward=float(np.linalg.norm((cb-dt*vb-ca)/scale));distance=max(forward,backward)
   if distance>radius:continue
   R[i,jj]=1.-distance/radius-.1*(gap/(fps*max_gap_seconds));allowed[i,jj]=True
   details[i,jj]=dict(source=a,target=b,source_end=int(tracks[a][-1,0]),target_start=int(tracks[b][0,0]),missing_frames=int(gap),forward_WH=forward,backward_WH=backward,reward=float(R[i,jj]))
 original=allowed.copy();initial=assign(R,allowed);objective=sum(float(R[i,jj]) for i,jj in initial);links=[];parent={}
 for i,jj in initial:
  alternate=allowed.copy();alternate[i,jj]=False;alternatives=assign(R,alternate);alt_objective=sum(float(R[ii,j]) for ii,j in alternatives)
  assert alt_objective<=objective+1e-8
  gain=objective-alt_objective
  if gain<margin:continue
  a,b=ids[i],ids[jj];assert tracks[a][-1,0]<tracks[b][0,0] and b not in parent;parent[b]=a;links.append(dict(**details[i,jj],global_assignment_margin=gain))
 for tid in ids:
  seen=set();h=tid
  while h in parent:
   assert h not in seen;seen.add(h);h=parent[h]
  heads[tid]=h
 for row in out:row[1]=heads[int(row[1])]
 assert len(set(zip(out[:,0],out[:,1])))==len(out),'Duplicate frame/ID after linking'
 assert out[:,[0,2,3,4,5,6,7,8,9]].tobytes()==rows[:,[0,2,3,4,5,6,7,8,9]].tobytes(),'Offline linker changed geometry/scores/order'
 return out,links,dict(tracklets=K,candidates=int(original.sum()),guarded_candidates=len(links),initial_assignment_links=len(initial),selected_links=len(links),remaining_public_IDs=len(set(out[:,1])))
