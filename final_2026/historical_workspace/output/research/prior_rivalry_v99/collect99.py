import common99 as c
import numpy as np,torch,json,csv,pickle,collections
from tracker84 import Tracker
from fusion import load as loadrank,scorer
from features96 import Stream
from features99 import features,assign

def main():
 p=c.verify();v95=c.V95;owner=c.module('v99_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;torch.set_num_threads(1);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);native=collections.defaultdict(list)
 for r in csv.DictReader(open(v95.verify()['prefix_matches'])):
  if r['variant']=='V82' and r['sequence'] in p['train_end'] and int(r['frame'])<=p['train_end'][r['sequence']]:native[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 data=[];ranks=[];stats=[]
 for inp in v95.inputs():
  seq=inp['sequence'];N=p['train_end'][seq];fr,st,off,dd,vv=v95.load_scene(seq,N);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};cache={};stream=Stream(inp['info']['fps']);t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');at=len(data);rt=len(ranks)
  def own(f,k):
   if (f,k) not in cache:cache[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return cache[f,k]
  def callback(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   if stage not in ['high','low','recovery']:return reward,allowed
   pp,qq=features(tt,stage,pool,indices,ov,pred,d,v,reward,allowed,stream);labels=np.full(allowed.shape,-1,np.int64);protect=np.zeros_like(allowed);chosen=dict(assign(reward,allowed));source=[]
   for i,tr in enumerate(pool):
    hh=stream.hist[tr.id];hi=stream.gallery.get(tr.id,{}).get('high',[]);refs=hi[-2:];ww=[own(r['frame'],r['det_index']) for r in refs];g=ww[0] if len(ww)==2 and ww[0] is not None and ww[0]==ww[1] else None;anchor=[x for x in native[seq,g] if x[0]<=refs[-1]['frame']] if g is not None else [];g=g if anchor and anchor[-1][1]==tr.id else None;source.append(g)
    for j,k in enumerate(indices):
     who=own(tt.frame,k)
     if allowed[i,j] and g is not None and who is not None:labels[i,j]=int(g==who)
    if i in chosen and labels[i,chosen[i]]==1:
     prior=[r for r in native[seq,g] if r[0]<tt.frame]
     if prior and prior[-1][1]==tr.id:protect[i,chosen[i]]=True
    js=np.flatnonzero(allowed[i]);yy=labels[i,js];known=yy>=0
    if not known.any():continue
    selected=chosen.get(i);hard=(yy==0)&((reward[i,js]>=max([reward[i,j] for j in js if labels[i,j]==1],default=float('inf'))-.5)|np.array([j==selected for j in js]));data.append(dict(scene=seq,frame=tt.frame,stage=stage,source=tr.id,source_GT=g,det_indices=[indices[j] for j in js],pair=pp[i,js],query=qq[i],teacher=reward[i,js].astype(np.float32),labels=yy,protected=protect[i,js],hard=hard,teacher_no_match=i not in chosen,supervised=bool((yy==1).any() or (yy>=0).all()),teacher_wrong_selected=bool(selected is not None and labels[i,selected]==0)))
   for j in range(len(indices)):
    pos=np.flatnonzero(labels[:,j]==1);neg=sorted(np.flatnonzero(labels[:,j]==0),key=lambda i:-reward[i,j])[:5]
    for i in pos:
     for k in neg:ranks.append(dict(scene=seq,frame=tt.frame,stage=stage,posp=pp[i,j],posq=qq[i],posr=float(reward[i,j]),negp=pp[k,j],negq=qq[k],negr=float(reward[k,j]),hard=chosen.get(k)==j))
   return reward,allowed
  t.memory_policy=callback
  for f in range(1,N+1):
   d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];out=np.asarray(t.update(d,v,fr[f]['actual_centres'])).reshape(-1,7);ref=np.asarray(fr[f]['outputs']).reshape(-1,7);assert out.shape==ref.shape and out.tobytes()==ref.tobytes();stream.step(t.events,d,v);t.events=[]
  rr=data[at:];stats.append(dict(scene=seq,frames=N,rows=len(rr),known_positive=sum(int((r['labels']==1).sum()) for r in rr),known_negative=sum(int((r['labels']==0).sum()) for r in rr),unknown=sum(int((r['labels']<0).sum()) for r in rr),hard_negatives=sum(int(r['hard'].sum()) for r in rr),protected_prior_pairs=sum(int(r['protected'].sum()) for r in rr),teacher_wrong_selected_rows=int(sum(r['teacher_wrong_selected'] for r in rr)),column_rival_pairs=len(ranks)-rt));print('COLLECT',stats[-1],flush=True)
 path=c.OUT/'examples.pkl';path.parent.mkdir(parents=True,exist_ok=True);pickle.dump(dict(rows=data,ranks=ranks),path.open('wb'),protocol=5);c.save(c.OUT/'collection.json',dict(per_scene=stats,examples_sha256=c.sha(path),all_baseline_outputs_exact=True,unknowns_not_negative=True));c.verify()
if __name__=='__main__':main()
