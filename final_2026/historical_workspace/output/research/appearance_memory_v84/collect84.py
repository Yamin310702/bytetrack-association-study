import bootstrap84 as c
import torch,numpy as np,json,hashlib,pickle,collections,heapq
from model82 import load
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from tracker import Tracker as Original
from memory84 import observe,candidate_group

def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);parent=c.b.c.verify();model,_=load(p['checkpoint']);base,_=loadrank(c.b.verify()['models'][0]['path']);fn=scorer(base);owner=c.module('v84_offline_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;reservoir={};counts=collections.Counter();checks=[]
 for e in parent['full_inputs']:
  seq=e['sequence'];bound=p['boundaries'][seq];spec=next(x for x in p['inputs'] if x['scene']==seq);assert c.sha(spec['path'])==spec['sha256'];z=np.load(spec['path']);gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,bound+1)};memo={};t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');plain=Original(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');maps={}
  def own(f,box):
   key=(int(f),np.asarray(box,np.float64).tobytes())
   if key not in memo:memo[key]=owner(box,gg[int(f)])
   return memo[key]
  def hook(tt,stage,pool,indices,overlap,pred,d,v,reward,allowed):
   phase='train' if tt.frame<=p['internal_train_end'][seq] else 'selection'
   for i,q in enumerate(pool):
    gap=tt.frame-q.last_seen-1;kind='lost' if gap>=1 else 'active'
    if not q.confirmed or (kind=='active' and tt.frame%5):continue
    group=candidate_group(tt,q,indices,d,v,pred)
    if group is None:counts['no_ready_bank_or_candidates']+=1;continue
    counts['group_candidates']+=1;recent=[own(ff,box) for ff,box,score in q.history[-2:]];when=tt.gallery[q.id][2] if q.id in tt.gallery else None;obs=next((h for h in q.history if h[0]==when),None);gallery=own(when,obs[1]) if obs is not None else None
    if len(recent)!=2 or recent[0] is None or recent[0]!=recent[1] or recent[0]!=gallery:counts['uncertain_source']+=1;continue
    source=recent[0];targets=[own(tt.frame,d[k,:4]) for k in group['indices']];labels=np.array([-1 if g is None else int(g==source) for g in targets],np.int64)
    if not (labels>=0).any():counts['all_candidates_unknown']+=1;continue
    bankGT=[own(a['frame'],a['box']) for a in group['history']];case=f'{seq}:{tt.frame}:{stage}:{q.id}';key=int(hashlib.sha256(case.encode()).hexdigest(),16);row=dict(case=case,scene=seq,frame=tt.frame,stage=stage,kind=kind,phase=phase,track_id=q.id,last_seen=q.last_seen,memory_frames=[a['frame'] for a in group['history']],source_GT=source,target_GT=targets,memory_GT=bankGT,labels=labels,allowed=np.array([bool(allowed[i,indices.index(k)]) for k in group['indices']]),**{k:group[k] for k in ['memory','quality','candidates','geometry']});bucket=(seq,phase,kind);limit=1000 if phase=='train' else 300;heap=reservoir.setdefault(bucket,[])
    if len(heap)<limit:heapq.heappush(heap,(-key,case,row))
    elif key< -heap[0][0]:heapq.heapreplace(heap,(-key,case,row))
   return reward,allowed
  t.memory_policy=hook
  for f in range(1,bound+1):
   _,x,tr=letterbox(c.Path(e['images'])/f'{f:06d}.jpg');lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
   with torch.inference_mode():raw=model.detector(x);feature=model.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d);centres,_=corrections(model,t,maps,feature,tr,e['info']['fps'])
   out=np.asarray(t.update(d,v,centres));ref=np.asarray(plain.update(d,v,centres));assert out.shape==ref.shape and out.tobytes()==ref.tobytes();observe(t,d,v);t.events=[];plain.events=[];maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   if f%100==0:print('COLLECT',seq,f,'kept',sum(len(h) for h in reservoir.values()),flush=True)
  checks.append(dict(scene=seq,frames=bound,GT_free_hook_output_exact_every_frame=True,all_input_memory_frames_strictly_past=True))
 rows=sorted([r for h in reservoir.values() for key,case,r in h],key=lambda r:r['case']);assert rows and all((r['frame']<=p['internal_train_end'][r['scene']])==(r['phase']=='train') for r in rows)
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(rows,h,pickle.HIGHEST_PROTOCOL)
 stat={}
 for phase in ['train','selection']:
  rr=[r for r in rows if r['phase']==phase];stat[phase]=dict(groups=len(rr),lost_groups=sum(r['kind']=='lost' for r in rr),positive_pairs=sum(int((r['labels']==1).sum()) for r in rr),negative_pairs=sum(int((r['labels']==0).sum()) for r in rr),unknown_pairs=sum(int((r['labels']<0).sum()) for r in rr),positive_outside_original_gate=sum(int(((r['labels']==1)&~r['allowed']).sum()) for r in rr),memory_contaminated_groups=sum(any(g is not None and g!=r['source_GT'] for g in r['memory_GT']) for r in rr))
 c.save(c.OUT/'data_stats.json',dict(split=stat,counts=dict(counts),per_bucket={str(k):len(v) for k,v in reservoir.items()},features_no_GT_or_ID=True,no_suffix_selection=True));c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'data_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl'),groups=len(rows),before_training=True));print(json.dumps(stat,indent=2));c.verify()
if __name__=='__main__':main()
