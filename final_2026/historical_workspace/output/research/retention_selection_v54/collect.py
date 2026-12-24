import common as c
import numpy as np,torch,collections
from calibration import load
from model import scorer
from tracker import Tracker

def main():
 p=c.prepare();torch.set_num_threads(1);owner=c.module('v54_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;m,_=load(p['generator']['path']);predict=scorer(m);inventory=[]
 for e in p['selection_inputs']:
  scene=e['sequence'];dest=c.OUT/'groups'/f'selection_{scene}.npz'
  if dest.exists():inventory.append(__import__('json').loads(dest.with_suffix('.json').read_text()));continue
  loaded=np.load(e['cache']);z={k:loaded[k] for k in loaded.files};loaded.close();v=np.load(e['features'])['reid'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);first=e['info']['first_original_frame'];owners={};snaps=[];groups=[];stats=collections.Counter();frames=e['info']['validation_frames']
  for f in range(1,frames+1):
   lo,hi=z['offsets'][f-1:f+1];gg=gt[gt[:,0]==first+f-1];owners[f]=[owner(b[:4],gg) for b in z['boxes'][lo:hi]]
  def own(f,box):
   lo,hi=z['offsets'][f-1:f+1];b=z['boxes'][lo:hi,:4];idx=np.flatnonzero((b==box).all(1));return owners[f][int(idx[0])] if len(idx) else None
  def observer(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   for i,t in enumerate(pool):
    if frame<e['selection_first_frame'] or not mask[i].any() or len(t.history)<2:continue
    recent=[own(h[0],h[1]) for h in t.history[-2:]]
    if recent[0] is None or recent[0]!=recent[1]:continue
    when=gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when)
    if own(when,gh[1])!=recent[0]:continue
    jj=np.flatnonzero(mask[i]);allj=np.flatnonzero(allowed[i]);snaps.append(dict(frame=frame,tid=t.id,anchor=recent[0],stage=stage,indices=[indices[j] for j in jj],all_indices=[indices[j] for j in allj],pair=pf[i,jj].copy(),query=qf[i].copy(),missing=frame-t.last_seen-1))
  t=Tracker(e['info']['fps'],'Learned',predict,observer=observer,max_low_gap=4,gate_mode='motion_appearance');plain=Tracker(e['info']['fps'],'Learned',predict,max_low_gap=4,gate_mode='motion_appearance')
  for f in range(1,frames+1):
   snaps.clear();lo,hi=z['offsets'][f-1:f+1];a=np.asarray(t.update(z['boxes'][lo:hi],v[lo:hi]),float);b=np.asarray(plain.update(z['boxes'][lo:hi],v[lo:hi]),float);assert a.shape==b.shape and a.tobytes()==b.tobytes()
   gg=gt[(gt[:,0]==first+f-1)&(gt[:,6]!=0)&(gt[:,7]==1)];present=set(gg[:,1].astype(int))
   for s in snaps:
    if s['anchor'] not in present:stats['target_not_annotated']+=1;continue
    ids=[owners[f][k] for k in s['indices']];y=np.array([-1 if a is None else int(a==s['anchor']) for a in ids],np.int8)
    if not (y>=0).any():stats['unknown_only']+=1;continue
    allowners=[owners[f][k] for k in s['all_indices']]
    if not (y==1).any() and (any(a is None for a in allowners) or s['anchor'] in allowners):stats['unproven_no_match']+=1;continue
    groups.append((s['pair'],s['query'],y,[f,s['tid'],s['anchor'],s['missing'],{'high':0,'low':1,'recovery':2}[s['stage']]]));stats['queries']+=1;stats['positive']+=int((y==1).any());stats['no_match']+=int(not (y==1).any());stats['mixed']+=int((y==1).any() and (y==0).any());stats['gap_positive']+=int(s['missing']>=1 and (y==1).any())
  assert groups;dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,pair=np.concatenate([g[0] for g in groups]),query=np.stack([g[1] for g in groups]),labels=np.concatenate([g[2] for g in groups]),offsets=np.r_[0,np.cumsum([len(g[2]) for g in groups])],meta=np.array([g[3] for g in groups]))
  row=dict(path=str(dest),sha256=c.sha(dest),phase='selection',scene=scene,frames=frames,observer_byte_exact=True,stats=dict(stats));c.save(dest.with_suffix('.json'),row);inventory.append(row);print('COLLECTED',scene,'selection',dict(stats),flush=True)
 c.save(c.OUT/'inventory.json',inventory)
if __name__=='__main__':main()
