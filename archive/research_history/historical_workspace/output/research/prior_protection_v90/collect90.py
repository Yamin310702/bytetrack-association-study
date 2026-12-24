"""Offline metadata enrichment on frozen V82 PREFIX traces only."""
import common90 as c
import numpy as np,pickle,csv,json,collections,torch
from tracker84 import Tracker
from features import assign
from fusion import load,scorer
from memory84 import observe,candidate_group
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);source=pickle.load(open(p['examples_path'],'rb'));wanted={r['case']:r for r in source};motion=collections.defaultdict(list)
 for r in csv.DictReader((c.a.b.b.OUT/'motion_corrections.csv').open()):
  if r['arm']=='joint_motion' and int(r['frame'])<=p['prefix_end'][r['sequence']]:motion[r['sequence'],int(r['frame'])].append(r)
 rank,_=load(c.a.b.b.verify()['models'][0]['path']);fn=scorer(rank);collected=[];checks=[]
 for inp in c.a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];assert seq in p['scenes'];N=p['prefix_end'][seq];z=np.load(next(x['path'] for x in p['inputs'] if x['scene']==seq));t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[]
  def hook(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   if not any(f'{seq}:{tt.frame}:{stage}:{q.id}' in wanted for q in pool):return reward,allowed
   chosen=dict(assign(reward,allowed))
   for i,q in enumerate(pool):
    case=f'{seq}:{tt.frame}:{stage}:{q.id}'
    if case not in wanted:continue
    r=wanted[case];g=candidate_group(tt,q,indices,d,v,pred)
    for k in ['memory','quality','candidates','geometry']:assert np.array_equal(r[k],g[k]),(case,k)
    br=np.array([reward[i,indices.index(k)] for k in g['indices']],np.float32);assert np.array_equal(br,r['base_reward']);protect=np.zeros(len(br),bool);dk=indices[chosen[i]] if i in chosen else None;pos=g['indices'].index(dk) if dk in g['indices'] else None
    if pos is not None and r['labels'][pos]==1 and r['allowed'][pos] and br[pos]>0:protect[pos]=True
    collected.append(dict(**r,protect=protect,actual_prior_det=dk,actual_prior_position=pos))
   return reward,allowed
  t.memory_policy=hook
  for f in range(1,N+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];expected=[q for q in t.tracks if q.confirmed and q.state=='lost' and 1<=f-q.last_seen-1<=4];mr=motion[seq,f];assert {q.id for q in expected}=={int(r['track_id']) for r in mr};centres={}
   for r in mr:
    q=next(q for q in expected if q.id==int(r['track_id']));b=np.asarray(q.box,np.float32);delta=np.array([float(r['neural_dx_WH']),float(r['neural_dy_WH'])],np.float32);neural=(b[:2]+b[2:])/2+delta*(b[2:]-b[:2]);centres[q.id]=.75*(q.filter.F@q.filter.x)[:2]+.25*neural
   out=t.update(d,v,centres);observe(t,d,v);rows.extend([[ff,tid,x,y,r-x,b-y,s,-1,-1,-1] for ff,tid,x,y,r,b,s in out]);t.events=[]
  path=c.OUT/'reference_prefix'/f'{seq}.csv';path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
  checks.append(dict(scene=seq,prefix_frames=N,no_image_or_suffix_evaluation=True,reference_output_sha256=c.sha(path)));print('PREFIX LABELS',seq,N,flush=True)
 collected.sort(key=lambda r:r['case']);assert len(collected)==2416 and {r['case'] for r in collected}==set(wanted);train=[r for r in collected if r['phase']=='train'];values=np.concatenate([r['base_reward'][r['protect']] for r in train]);assert len(values)>0 and np.all(values>0);scale=float(np.median(values));assert scale>0
 c.OUT.mkdir(parents=True,exist_ok=True)
 with (c.OUT/'examples.pkl').open('wb') as f:pickle.dump(collected,f,pickle.HIGHEST_PROTOCOL)
 c.save(c.OUT/'data_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl'),groups=len(collected),train_protected_pairs=len(values),selection_protected_pairs=sum(int(r['protect'].sum()) for r in collected if r['phase']=='selection'),scale_train_only_median=scale,before_training=True));c.save(c.OUT/'collection_checks.json',checks);print('DATA',json.loads((c.OUT/'data_lock.json').read_text()),flush=True);c.verify()
if __name__=='__main__':main()
