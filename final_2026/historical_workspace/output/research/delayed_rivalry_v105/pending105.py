"""Causal pending-cohort builder and online output-ID decoder. No GT imports."""
import numpy as np,torch,collections
from features96 import PAIR_NAMES as OLD_PAIR,QUERY_NAMES as OLD_QUERY
from assignment import iou_matrix
from features import assign
PAIR_NAMES=OLD_PAIR+['pending_age_3frames','log_new_observations','last2_new_cos','mean_source_new_cos','best_rival_cos','rival_cos_margin','rival_count_log','new_crop_max_overlap','prediction_available']
QUERY_NAMES=OLD_QUERY+['pending_age_3frames','log_new_observations','last2_new_cos','crop_max_overlap','pending_count_log','max_rival_cos']
MAX_AGE=3

def observation(e,d,v):
 k=e['det_index'];return dict(frame=e['frame'],det_index=k,box=d[k,:4].copy(),score=float(d[k,4]),vector=v[k].copy())
def register(queries,stream):
 out=[]
 for q in queries:
  banks=[]
  for r in q['candidates']:
   old=r['old_ID'];g=stream.gallery[old];banks.append(dict(**r,gallery=g,last_source_box=stream.hist[old][-1]['box'],source_birth=stream.birth[old]))
  out.append(dict(query=q,banks=banks,confirmation=q['frame']))
 return out
class Pending:
 def __init__(self,fps):self.fps=fps;self.pending={};self.expiries=[]
 def add(self,registered):
  for p in registered:
   k=p['query']['new_ID'];assert k not in self.pending;self.pending[k]=p
 def build(self,fr,stage,d,v,stream):
  f=fr['frame'];pre={r['id']:r for r in fr['pre']};pred={} if stage is None else dict(zip(stage['ids'],stage['predictions']));active={int(r[1]) for r in np.asarray(fr['outputs']).reshape(-1,7)};current={e['track_id']:observation(e,d,v) for e in fr['events']};born={e['track_id'] for e in fr['events'] if e['stage']=='birth'}
  for k,p in list(self.pending.items()):
   if f-p['confirmation']>MAX_AGE:self.expiries.append(dict(frame=f,new_ID=k,reason='age_expired'));del self.pending[k]
  cohort=set(self.pending)|born;obs={k:stream.hist[k]+([current[k]] if k in current else []) for k in cohort};out=[]
  for new,p in sorted(self.pending.items()):
   hh=obs[new]
   if new not in active or new not in current or len(hh)<2 or np.linalg.norm(current[new]['vector'])==0:continue
   q0=p['query'];birth=q0['birth'];age=f-p['confirmation'];z=hh[0];last=current[new];u0=z['vector'];u=last['vector'];b=last['box'];lastcos=float(hh[-2]['vector']@u);candidates=[];rivalmax=[];cropover=0.
   other=[k for k in range(len(d)) if k!=last['det_index']]
   if other:cropover=float(iou_matrix([b],d[other,:4]).max())
   for bank in p['banks']:
    old=bank['old_ID'];s=pre.get(old);g=bank['gallery'];high=g['high'];ema=g['ema'];oldbox=bank['last_source_box'];pr=pred.get(old,oldbox);wh=np.maximum(oldbox[2:]-oldbox[:2],1.);delta=((b[:2]+b[2:])/2-(pr[:2]+pr[2:])/2)/wh;ratio=np.maximum((b[2:]-b[:2])/wh,1e-4);occupied=old in active;overlap=s is not None and s['last_seen']>=birth;alive=s is not None and s['confirmed'] and f-s['last_seen']-1<=int(self.fps);ready=len(high)>=2;allowed=alive and ready and not occupied and not overlap and old not in self.pending;lastseen=s['last_seen'] if s else int(round(q0['frame']-bank['x'][15]*self.fps));cons=float(high[-1]['vector']@high[-2]['vector']) if ready else 0.;cc0=float(ema@u0);cc=float(ema@u);lastv=high[-1]['vector'];ov=float(iou_matrix([pr],[b])[0,0]);srcov=float(iou_matrix([oldbox],[b])[0,0]);base=bank['x'].copy();base[:8]=[cc0,cc,min(cc0,cc),float(lastv@u0),float(lastv@u),max(float(r['vector']@u) for r in high),cons,float(u0@u)];base[8:16]=[ov,srcov,*delta,float(np.linalg.norm(delta)),*np.log(ratio),(f-lastseen)/self.fps];base[16]=(f-high[-1]['frame'])/self.fps;base[19:25]=[z['score'],last['score'],float(occupied),float(overlap),float(ready),(f-bank['source_birth'])/self.fps]
    rivals=[]
    for k in cohort-{new}:
     rr=obs[k];other_pending=self.pending.get(k);other_birth=other_pending['query']['birth'] if other_pending else f
     if bank['source_birth']>=other_birth or s is None or s['last_seen']>=other_birth or occupied:continue
     if other_pending is not None and not any(bb['old_ID']==old for bb in other_pending['banks']):continue
     if k not in current or not rr or np.linalg.norm(rr[-1]['vector'])==0:continue
     rivals.append(min(float(ema@r['vector']) for r in rr[-2:]))
    best=max(rivals,default=0.);rivalmax.append(best);mean=float(np.mean([ema@r['vector'] for r in hh[-4:]]));x=np.r_[base,age/3.,np.log1p(len(hh)),lastcos,mean,best,min(cc0,cc)-best,np.log1p(len(rivals)),cropover,float(old in pred)].astype(np.float32);assert len(x)==35;candidates.append(dict(old_ID=old,x=x,allowed=bool(allowed),high_refs=bank['high_refs'],recent_refs=bank['recent_refs'],source_pending=old in self.pending,source_alive=bool(alive)))
   xx=np.array([r['x'] for r in candidates],np.float32).reshape(-1,35);al=np.array([r['allowed'] for r in candidates],bool);eligible=xx[al];cs=sorted(eligible[:,2],reverse=True) if len(eligible) else [];qq=np.array([np.log1p(int(al.sum())),np.log1p(len(candidates)),cs[0] if cs else 0.,cs[0]-cs[1] if len(cs)>1 else 0.,float(eligible[:,8].max()) if len(eligible) else 0.,float(eligible[:,12].min()) if len(eligible) else 10.,float(u0@u),z['score'],last['score'],float(eligible[:,6].mean()) if len(eligible) else 0.,float(eligible[:,15].max()) if len(eligible) else 0.,float(eligible[:,1].max()) if len(eligible) else 0.,age/3.,np.log1p(len(hh)),lastcos,cropover,np.log1p(len(cohort)),max(rivalmax,default=0.)],np.float32);assert len(qq)==18
   out.append(dict(frame=f,new_ID=new,birth=birth,confirmation=p['confirmation'],age=age,new_refs=[(r['frame'],r['det_index']) for r in hh[-2:]],all_new_refs=[(r['frame'],r['det_index']) for r in hh],candidates=candidates,pair=xx,allowed=al,query=qq,cohort_IDs=sorted(cohort),prior_published_observations=max(0,len(hh)-2)))
  return out
 def finish(self,f,committed):
  for k in committed:self.pending.pop(k,None)
  for k,p in list(self.pending.items()):
   if f-p['confirmation']>=MAX_AGE:self.expiries.append(dict(frame=f,new_ID=k,reason='deadline_no_commit'));del self.pending[k]
class Decoder:
 def __init__(self,model,bias,delay):
  self.model=model;self.bias=bias;self.delay=delay;self.aliases={};self.actions=[];self.decisions=[];self.collisions=[];self.waits=[]
 def apply(self,f,raw,queries):
  al=self.aliases;active={int(r[1]) for r in raw};committed=[]
  if queries:
   sources=sorted({r['old_ID'] for q in queries for r in q['candidates']});reward=np.zeros((len(queries),len(sources)));allowed=np.zeros_like(reward,bool)
   for i,q in enumerate(queries):
    with torch.inference_mode():score,no=self.model(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
    sc=score.numpy()[0];n=float(no[0])
    for j,r in enumerate(q['candidates']):
     old=r['old_ID'];k=sources.index(old);allowed[i,k]=r['allowed'] and q['new_ID'] not in al and q['new_ID'] not in al.values() and old not in al and old not in al.values();reward[i,k]=float(sc[j])-n-self.bias
    self.decisions.append(dict(frame=f,new_ID=q['new_ID'],age=q['age'],mature=q['age']>=self.delay,no_match=n,eligible=int(allowed[i].sum()),max_advantage=float(reward[i,allowed[i]].max()) if allowed[i].any() else None,cohort=len(queries)))
   for i,j in assign(reward,allowed):
    q=queries[i];new=q['new_ID'];old=sources[j]
    if q['age']<self.delay:self.waits.append(dict(frame=f,new_ID=new,old_ID=old,age=q['age'],reason='immature_winner_no_reservation'));continue
    assert new not in al and new not in al.values() and old not in al and old not in al.values();al[new]=old;committed.append(new);self.actions.append(dict(frame=f,new_ID=new,old_ID=old,age=q['age'],confirmation=q['confirmation'],advantage=float(reward[i,j]),bias=self.bias,delay=self.delay,published_earlier_frames=q['prior_published_observations']))
  groups=collections.defaultdict(list)
  for k in active:groups[al.get(k,k)].append(k)
  for canonical,tids in groups.items():
   if len(tids)>1:
    for tid in tids:
     if tid in al:self.collisions.append(dict(frame=f,new_ID=tid,old_ID=al.pop(tid)))
  rr=raw.copy()
  for r in rr:r[1]=al.get(int(r[1]),int(r[1]))
  assert len({int(r[1]) for r in rr})==len(rr);assert not (set(al)&set(al.values()));assert np.array_equal(rr[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]])
  return rr,committed
