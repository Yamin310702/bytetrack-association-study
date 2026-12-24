import common109 as c
import numpy as np,torch,json,csv,configparser,inspect
from features96 import Stream,PAIR_NAMES,QUERY_NAMES
import decoder96 as de
from model95 import load as load95
from model108 import load

def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def save(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,default=plain,indent=2))
class Ablation(torch.nn.Module):
 def __init__(self,m,mode):super().__init__();self.m=m;self.mode=mode
 def forward(self,p,q):
  s,n,bs,bn,dp,dn=self.m.components(p,q)
  return (s,bn) if self.mode=='candidate_only' else (bs,n)

def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();c.save(c.OUT/'replay_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json')));seed=p['seed'];refspec=next(r for r in c.a.verify()['teacher_models'] if r['seed']==seed);ref=load95(refspec['path'])[0];m=load(c.a.OUT/'models'/f's{seed}/full.pt')[0];init={k:v.clone() for k,v in m.state_dict().items()};torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);original=de.assign;ctx={};allactions=[];allcollisions=[];allqueries=[];allmaps=[];allblocks=[];manifest=[];layout={}
 def hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];sources=loc['sources'];mask=allowed.copy();before=original(reward,allowed);name=ctx['name'];frame=ctx['frame'];seq=ctx['seq'];drop=[]
  for i,q in enumerate(qs):
   if name=='teacher_veto':
    with torch.inference_mode():s,n=ref(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
    for j,r in enumerate(q['candidates']):
     if float(s[0,j])-float(n[0])-refspec['bias']<=0:mask[i,sources.index(r['old_ID'])]=False
   for t in p['targets']:
    enabled=(t['role']=='known_wrong_person' and name in ['block_wrong819','block_both']) or (t['role']=='candidate_cause_of_extra_switch145' and name in ['block_ambiguous141','block_both']) or (t['role']=='correct_relink_to_preserve' and name=='block_correct1392')
    if enabled and seq==t['scene'] and frame==t['frame'] and q['new_ID']==t['new_ID']:
     assert any(ii==i and sources[jj]==t['old_ID'] for ii,jj in before);mask[i,:]=False;drop.append(dict(method=name,scene=seq,frame=frame,new_ID=q['new_ID'],old_ID=t['old_ID']))
  pairs=original(reward,mask);allblocks.extend(drop)
  if name in ['V95','V108']:
   for i,q in enumerate(qs):
    with torch.inference_mode():s,n,bs,bn,dp,dn=m.components(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
    allqueries.append(dict(method=name,scene=seq,frame=frame,new_ID=q['new_ID'],birth=q['birth'],new_refs=q['new_refs'],query=q['query'],aliases_before=dict(loc['al']),chosen=next((sources[j] for ii,j in pairs if ii==i),None),candidates=[dict(old_ID=r['old_ID'],structural_allowed=r['allowed'],alias_allowed=bool(allowed[i,sources.index(r['old_ID'])]),V95_margin=float(bs[0,j])-float(bn[0]),V108_margin=float(s[0,j])-float(n[0]),candidate_delta=float(dp[0,j]),no_match_delta=float(dn[0]),pair=q['pair'][j],high_refs=r['high_refs'],recent_refs=r['recent_refs']) for j,r in enumerate(q['candidates'])]))
  return pairs
 de.assign=hook
 try:
  for seq in p['scenes']:
   root=c.Path(c.a.V96.verify()['data_root'])/'train'/seq;cf=configparser.ConfigParser();cf.read(root/'seqinfo.ini');N=int(cf['Sequence']['seqLength']);st=Stream(float(cf['Sequence']['frameRate']));decoders={name:de.Decoder({seed:ref if name=='V95' else Ablation(m,name) if name in ['candidate_only','no_match_only'] else m},{seed:refspec['bias'] if name=='V95' else 0}) for name in p['methods']};rows={name:[] for name in decoders}
   with np.load(c.a.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,high in c.a.frames('external',seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=st.queries(fr,high,d,v);maps={}
    for name,decoder in decoders.items():
     ctx.update(name=name,frame=f,seq=seq);out=decoder.apply(f,raw,qs)[seed];rows[name].extend(de.export(out))
     if name in ['V95','V108']:maps[name]=[int(r[1]) for r in out]
    allmaps.append(dict(scene=seq,frame=f,raw_IDs=[int(r[1]) for r in raw],V95_IDs=maps['V95'],V108_IDs=maps['V108']));st.step(fr['events'],d,v)
   assert f==N
   for name,variant in [('V95',f'V95_s{seed}'),('V108',f'raw_s{seed}')]:
    old=np.loadtxt(c.a.OUT/f'tracking/external/MOT17/trackers/{variant}/data/{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(old,np.array(rows[name])),(seq,name,'control mismatch')
   base=np.array(rows['V108'])
   for name,rr in rows.items():
    arr=np.array(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr)
    if name.startswith('block_'):
     bb=[r for r in allblocks if r['method']==name and r['scene']==seq]
     if bb:ff=min(r['frame'] for r in bb);assert np.array_equal(arr[arr[:,0]<ff],base[base[:,0]<ff])
     else:assert np.array_equal(arr,base)
    path=c.OUT/f'tracking/audit/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),diagnostic_only=True,GT_runtime=False));manifest.append(dict(path=str(path),sha256=c.sha(path)))
    allactions.extend(dict(method=name,scene=seq,**r) for r in decoders[name].actions);allcollisions.extend(dict(method=name,scene=seq,**r) for r in decoders[name].collisions)
   layout[seq]=dict(validation_frames=N,first_original_frame=1);print('AUDIT REPLAY',seq,'9variants',flush=True)
 finally:de.assign=original
 assert all(torch.equal(v,init[k]) for k,v in m.state_dict().items());save(c.OUT/'audit_queries.json',allqueries);save(c.OUT/'audit_actions.json',allactions);save(c.OUT/'audit_collisions.json',allcollisions);save(c.OUT/'audit_mapping.json',allmaps);save(c.OUT/'audit_blocks.json',allblocks);c.save(c.OUT/'audit_layout.json',layout);c.save(c.OUT/'audit_complete.json',dict(methods=p['methods'],predictions=manifest,controls_exact=True,all_models_frozen=True,prefixes_unchanged=True));c.verify()
if __name__=='__main__':main()
