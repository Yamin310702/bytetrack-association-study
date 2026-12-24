"""GT-free, box-preserving ONLINE output-ID stitching; never alters V82 states."""
import common94 as c
import numpy as np,json,csv,gzip,pickle,collections
from assignment import iou_matrix

def load_scene(seq,limit):
 p=c.verify();frames={};stage={};spec=next(x for x in p['cache'] if x['scene']==seq)
 with np.load(spec['path']) as z:off=z['offsets'][:limit+1].copy();n=int(off[-1]);d=z['boxes'][:n].copy();v=z['reid'][:n].copy()
 with gzip.open(p['traces'][seq]['path'],'rb') as fh:
  while True:
   try:r=pickle.load(fh)
   except EOFError:break
   if r['method']!='V82' or r['frame']>limit:continue
   if r['kind']=='frame':frames[r['frame']]=r
   elif r['stage']=='high':stage[r['frame']]=r
 return frames,stage,off,d,v

def rollout(seq,limit,cosine):
 frames,stages,off,dets,vectors=load_scene(seq,limit);fps=next(x['info']['fps'] for x in c.a.inputs() if x['sequence']==seq);gallery={};hist=collections.defaultdict(list);birth={};aliases={};last_output={};output_history=collections.defaultdict(set);rows=[];actions=[];decisions=[];collisions=[]
 for f in range(1,limit+1):
  fr=frames[f];events=fr['events'];d=dets[off[f-1]:off[f]];v=vectors[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);active={int(r[1]) for r in raw};pre={r['id']:r for r in fr['pre']};st=stages.get(f);pred={} if st is None else dict(zip(st['ids'],st['predictions']));proposals=[]
  if cosine is not None:
   for ev in events:
    new=ev['track_id']
    if ev['stage']!='confirmation' or new not in active or birth.get(new)!=f-1 or new in aliases:continue
    prev=hist[new];k=ev['det_index']
    if len(prev)!=1 or prev[0]['frame']!=f-1 or prev[0]['score']<.6 or float(d[k,4])<.6:continue
    b0=prev[0]['box'];b1=d[k,:4];u0=prev[0]['vector'];u1=v[k];candidates=[]
    if np.linalg.norm(u0)==0 or np.linalg.norm(u1)==0:continue
    for old,q in pre.items():
     if old==new or not q['confirmed'] or old in active or q['last_seen']>=birth[new] or not 1<=f-q['last_seen']-1<=int(fps) or old not in gallery or old not in pred:continue
     # Do not merge already aliased identities/chains or histories that overlapped.
     if old in aliases or old in aliases.values() or new in aliases.values():continue
     high=gallery[old]['high']
     if len(high)<2:continue
     oldco=float(high[-1]@high[-2])
     if oldco<.9:continue
     wh=q['box'][2:]-q['box'][:2];ratio=(b1[2:]-b1[:2])/np.maximum(wh,1.)
     if np.any(ratio<.5) or np.any(ratio>2.):continue
     ov=float(iou_matrix([pred[old]],[b1])[0,0])
     if ov<.1:continue
     ema=gallery[old]['ema'];s0=float(ema@u0);s1=float(ema@u1);score=min(s0,s1);candidates.append(dict(old=old,score=score,previous_cos=s0,current_cos=s1,prediction_IoU=ov,source_high_consistency=oldco,source_last_seen=q['last_seen']))
    candidates.sort(key=lambda r:(-r['score'],r['old']))
    if candidates:
     best=candidates[0];runner=candidates[1]['score'] if len(candidates)>1 else 0.;margin=best['score']-runner;accepted=best['score']>=cosine and margin>=.05;decisions.append(dict(scene=seq,frame=f,new_ID=new,candidate_old_ID=best['old'],score=best['score'],margin=margin,accepted=accepted,**{k:vv for k,vv in best.items() if k not in ['old','score']}))
     if accepted:proposals.append(dict(scene=seq,frame=f,new_ID=new,old_ID=best['old'],score=best['score'],margin=margin,**{k:vv for k,vv in best.items() if k not in ['old','score']}))
   # A lost identity may be proposed by two young tracklets; refuse ambiguous rivals.
   grouped=collections.defaultdict(list)
   for r in proposals:grouped[r['old_ID']].append(r)
   for old,rr in grouped.items():
    if len(rr)==1:aliases[rr[0]['new_ID']]=old;actions.append(rr[0])
  # If an old raw track later returns, break its alias before emitting duplicate IDs.
  groups=collections.defaultdict(list)
  for tid in active:groups[aliases.get(tid,tid)].append(tid)
  for target,tids in groups.items():
   if len(tids)>1:
    for tid in tids:
     if tid in aliases:collisions.append(dict(scene=seq,frame=f,new_ID=tid,old_ID=aliases.pop(tid)))
  out=raw.copy()
  for r in out:
   rawid=int(r[1]);r[1]=aliases.get(rawid,rawid);last_output[rawid]=f;output_history[rawid].add(f)
  assert len({int(r[1]) for r in out})==len(out)
  assert out.shape==raw.shape and np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]])
  for ff,tid,l,top,right,bottom,score in out:rows.append([int(ff),int(tid),l,top,right-l,bottom-top,score,-1,-1,-1])
  # Memory write follows exact existing high/birth/confirmation EMA rule; no GT.
  for ev in events:
   tid=ev['track_id'];k=ev['det_index'];bb=d[k,:4].copy();vv=v[k].copy();score=float(d[k,4]);hist[tid].append(dict(frame=f,box=bb,vector=vv,score=score))
   if ev['stage']=='birth':birth[tid]=f
   if ev['stage'] in ['birth','high','confirmation'] and np.linalg.norm(vv)>0:
    ema=vv.copy()
    if tid in gallery:ema=.9*gallery[tid]['ema']+.1*vv;ema/=np.linalg.norm(ema)
    hh=[] if tid not in gallery else gallery[tid]['high'];gallery[tid]=dict(ema=ema,high=(hh+[vv])[-2:])
 return rows,actions,decisions,collisions

def main(phase):
 p=c.verify();spec=json.loads((c.OUT/'pilot_plan.json').read_text());assert c.sha(c.OUT/'pilot_plan.json')==json.loads((c.OUT/'pilot_lock.json').read_text())['sha256'];methods={'V82':None}
 if phase=='train':methods.update({f'stitch_c{int(k*100)}':k for k in spec['cosine_candidates']})
 else:
  s=json.loads((c.OUT/'selection.json').read_text());methods[s['selected_method']]=s['selected_cosine']
 checks=[];actions=[];decisions=[];collision=[];layouts={};predhash=[]
 for seq in p['scenes']:
  limit=p['train_end'][seq] if phase=='train' else p['prefix_end'][seq];first=1 if phase=='train' else p['train_end'][seq]+1;layouts[seq]=dict(validation_frames=limit-first+1,first_original_frame=first)
  for method,k in methods.items():
   rr,aa,dd,cc=rollout(seq,limit,k);rr=[r for r in rr if r[0]>=first]
   for r in rr:r[0]-=first-1
   path=c.OUT/'tracking'/phase/'MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as fh:csv.writer(fh).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,boxes_unchanged=True));predhash.append(dict(phase=phase,method=method,scene=seq,path=str(path),sha256=c.sha(path)));actions.extend(dict(method=method,**x) for x in aa);decisions.extend(dict(method=method,**x) for x in dd);collision.extend(dict(method=method,**x) for x in cc);checks.append(dict(phase=phase,method=method,scene=seq,all_raw_output_boxes_preserved=True,no_duplicate_output_ID=True,GT_runtime=False,action_count=len(aa)))
   if method=='V82':
    ref=c.a.OUT/'tracking/internal/MOT17/trackers/V82/data'/f'{seq}.txt' if phase=='internal' else None
    if ref is not None:
     x=np.loadtxt(ref,delimiter=',',ndmin=2);y=np.asarray(rr);assert x.shape==y.shape and x.tobytes()==y.tobytes()
   print('PILOT',phase,seq,method,'actions',len(aa),'collisions',len(cc),flush=True)
 for name,values in [('actions',actions),('decisions',decisions),('collisions',collision)]:
  c.save(c.OUT/f'{phase}_{name}.json',values)
 c.save(c.OUT/f'{phase}_checks.json',checks);c.save(c.OUT/f'{phase}_layout.json',layouts);c.save(c.OUT/f'{phase}_methods.json',list(methods));c.save(c.OUT/f'{phase}_prediction_lock.json',predhash)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=['train','internal'],required=True);main(q.parse_args().phase)
