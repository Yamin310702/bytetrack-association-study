"""GT recheck, duplicate-source exclusion, old-data novelty, episode accounting."""
import common as c
import json,gzip,collections,hashlib,bisect
import numpy as np
from labels import owner

def fingerprint(scene,frame,gid,stage,p,q,prior,labels=None):
 h=hashlib.sha256(json.dumps([scene,int(frame),int(gid),int(stage)]).encode())
 for a in [p,q,prior]:h.update(np.ascontiguousarray(a,np.float32).tobytes())
 if labels is not None:h.update(np.ascontiguousarray(labels,np.int8).tobytes())
 return h.hexdigest()
def main():
 p=c.verify();oldroot=c.ROOT/'shared_yolov8_motion/rollout_data_v31/results';oldcontexts=set();oldfeatures=set();oldevents=set()
 for e in json.loads((oldroot/'group_inventory.json').read_text()):
  if e['phase']!='train':continue
  file=oldroot/e['path'];assert c.sha(file)==e['sha256'];loaded=np.load(file);z={k:loaded[k] for k in loaded.files};loaded.close()
  for j,meta in enumerate(z['meta']):
   f,tid,g,stage=map(int,meta[:4]);a,b=z['offsets'][j:j+2];oldevents.add((e['scene'],f,g,stage));oldfeatures.add(fingerprint(e['scene'],f,g,stage,z['pair'][a:b],z['query'][j],z['prior'][a:b]));oldcontexts.add(fingerprint(e['scene'],f,g,stage,z['pair'][a:b],z['query'][j],z['prior'][a:b],z['labels'][a:b]))
 for rel in ['real_rival_collection_v39','additional_rivals_v41']:
  root=c.ROOT/rel/'results'
  for e in json.loads((root/'inventory.json').read_text()):
   file=root/e['path'];loaded=np.load(file);z={k:loaded[k] for k in loaded.files};loaded.close()
   with gzip.open(file.with_suffix('.audit.json.gz'),'rt') as h:rr=json.load(h)
   for j,r in enumerate(rr):
    f,g=r['frame'],r['source_GT'];stage={'high':0,'low':1,'recovery':2}[r['stage']];a,b=z['offsets'][j:j+2];oldevents.add((r['sequence'],f,g,stage));oldcontexts.add(fingerprint(r['sequence'],f,g,stage,z['pair'][a:b],z['query'][j],z['prior'][a:b],z['labels'][a:b]))
 for r in json.loads((c.ROOT/'recovery_failure_audit_v43/results/hard_queries.json').read_text()):
  stage={'high':0,'low':1,'recovery':2}[r['stage']];oldevents.add((r['sequence'],r['frame'],r['source_GT'],stage));oldcontexts.add(fingerprint(r['sequence'],r['frame'],r['source_GT'],stage,r['pair'],r['query'],r['prior'],r['labels']))
 retained=[];held=[];allindex=[];reviews=[];rawtotal=0
 for e in json.loads((c.OUT/'inventory.json').read_text()):
  scene=e['scene'];inp=next(i for i in p['inputs'] if i['sequence']==scene);file=c.OUT/e['path'];assert c.sha(file)==e['sha256'];loaded=np.load(file);z={k:loaded[k] for k in loaded.files};loaded.close()
  with gzip.open(file.with_suffix('.audit.json.gz'),'rt') as h:rr=json.load(h)
  with gzip.open(file.with_suffix('.review.json.gz'),'rt') as h:reviews+=json.load(h)
  gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);by={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};d=np.load(inp['cache']);boxes=d['boxes'];off=d['offsets'];memo={};archives={}
  for method in p['methods']:
   path=c.Path(p['archive_reference'])/scene/f'{method["name"]}.npz';o=np.load(path)['observations'];of=collections.defaultdict(list);ot=collections.defaultdict(list)
   for f,t,k in o:of[int(f)].append((int(t),int(k)));ot[int(t)].append((int(f),int(k)))
   archives[method['name']]=(of,ot)
  def own(f,k):
   key=(f,k)
   if key not in memo:memo[key]=owner(boxes[off[f-1]+k,:4],by.get(f,np.empty((0,9))))
   return memo[key]
  for j,r in enumerate(rr):
   rawtotal+=1;f=r['frame'];gid=r['source_GT'];a,b=z['offsets'][j:j+2];y=z['labels'][a:b];assert y.tolist()==r['labels'];assert z['meta'][j,:3].tolist()==[f,r['source_track'],gid];assert np.isfinite(z['pair'][a:b]).all() and np.isfinite(z['query'][j]).all();assert max(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']])<f
   for ff,bb in zip(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']],r['anchor_boxes']+r['recent_boxes']+[r['gallery_box']]):assert owner(bb,by[ff])==gid
   owners=[own(f,k) for k in r['candidate_indices']];assert owners==r['owners'];assert [-1 if g is None else int(g==gid) for g in owners]==r['labels'];of,ot=archives[r['method']];selected=next((k for t,k in of[f] if t==r['source_track']),None);assert selected==r['selected_index']
   if r['kind']=='missed_positive':assert selected is None and 1 in r['labels'] and -1 not in r['labels']
   elif r['kind']=='wrong_choice_rival':assert selected is not None and own(f,selected)!=gid and own(f,selected) is not None and 1 in r['labels'] and 0 in r['labels']
   elif r['kind']=='false_accept_no_match':assert selected is not None and all(v==0 for v in r['labels']) and all(own(f,k) is not None and own(f,k)!=gid for k in r['all_gate_indices'])
   duplicate=[]
   if 1 in r['labels']:
    for tid,k in of[f]:
     if tid==r['source_track'] or own(f,k)!=gid:continue
     hist=ot[tid];times=[v[0] for v in hist];past=hist[:bisect.bisect_left(times,f)];recent=past[-2:];gallery=next(((ff,kk) for ff,kk in reversed(past) if boxes[off[ff-1]+kk,4]>=.6),None)
     if len(recent)==2 and all(own(ff,kk)==gid for ff,kk in recent) and gallery is not None and own(*gallery)==gid:duplicate.append(tid)
   stage={'high':0,'low':1,'recovery':2}[r['stage']];ev=(scene,f,gid,stage);ch=fingerprint(scene,f,gid,stage,z['pair'][a:b],z['query'][j],z['prior'][a:b],y);fh=fingerprint(scene,f,gid,stage,z['pair'][a:b],z['query'][j],z['prior'][a:b]);meta=dict(r,raw_NPZ=str(file),raw_query_row=j,duplicate_consistent_target_tracks=duplicate,event_previously_seen=ev in oldevents,exact_context_previously_seen=ch in oldcontexts,features_previously_seen_in_V31=fh in oldfeatures)
   reason='competing_consistent_source_already_covers_target' if duplicate else 'exact_context_already_archived' if ch in oldcontexts else None;meta['curation_exclusion']=reason;allindex.append(meta)
   if reason:held.append(meta);continue
   retained.append(dict(meta=meta,p=z['pair'][a:b].copy(),q=z['query'][j].copy(),prior=z['prior'][a:b].copy(),labels=y.copy(),numeric_meta=z['meta'][j].copy()))
 # Failure-run IDs: contiguous frames of same scene/GT, across stages/seeds.
 per=collections.defaultdict(set)
 for r in retained:per[r['meta']['sequence'],r['meta']['source_GT']].add(r['meta']['frame'])
 runmap={}
 for (scene,gid),ff in per.items():
  last=None;start=None
  for f in sorted(ff):
   if last is None or f>last+1:start=f
   runmap[scene,gid,f]=f'{scene}:GT{gid}:run{start}';last=f
 for r in retained:r['meta']['failure_run']=runmap[r['meta']['sequence'],r['meta']['source_GT'],r['meta']['frame']]
 def export(name,rr):
  file=c.OUT/f'{name}.npz'
  if rr:np.savez_compressed(file,pair=np.concatenate([r['p'] for r in rr]),query=np.stack([r['q'] for r in rr]),prior=np.concatenate([r['prior'] for r in rr]),labels=np.concatenate([r['labels'] for r in rr]),offsets=np.r_[0,np.cumsum([len(r['labels']) for r in rr])],meta=np.stack([r['numeric_meta'] for r in rr]))
  else:np.savez_compressed(file,pair=np.empty((0,18),np.float32),query=np.empty((0,9),np.float32),prior=np.empty(0,np.float32),labels=np.empty(0,np.int8),offsets=np.array([0]),meta=np.empty((0,6),np.int64))
  c.save(file.with_suffix('.json'),dict(contexts=len(rr),sha256=c.sha(file),source='GT proxy verified,not human-certified',training=False));c.save(c.OUT/f'{name}_records.json',[r['meta'] for r in rr]);return len(rr)
 export('curated_all',retained);fresh=[r for r in retained if not r['meta']['event_previously_seen']];old=[r for r in retained if r['meta']['event_previously_seen']];export('new_event_groups',fresh);export('existing_event_new_contexts',old);c.save(c.OUT/'held_contexts.json',held);c.save(c.OUT/'review_sample.json',reviews)
 columns=['query_id','sequence','frame','method','source_GT','stage','missing','kind','event_id','failure_run','event_previously_seen','exact_context_previously_seen','human_review'];c.write(c.OUT/'curated_index.csv',[{k:r['meta'].get(k) for k in columns} for r in retained]);c.write(c.OUT/'raw_curation_index.csv',[dict(query_id=r['query_id'],sequence=r['sequence'],frame=r['frame'],kind=r['kind'],exclusion=r['curation_exclusion'] or '',event_previously_seen=r['event_previously_seen'],exact_context_previously_seen=r['exact_context_previously_seen']) for r in allindex])
 def summarize(rr):
  return dict(contexts=len(rr),unique_events=len({r['meta']['event_id'] for r in rr}),scene_GT_ids=len({(r['meta']['sequence'],r['meta']['source_GT']) for r in rr}),failure_runs=len({r['meta']['failure_run'] for r in rr}),classes=dict(collections.Counter(r['meta']['kind'] for r in rr)),stages=dict(collections.Counter(r['meta']['stage'] for r in rr)),actual_source_missing1plus=sum(r['meta']['missing']>=1 for r in rr))
 summary=dict(raw_contexts=rawtotal,excluded=dict(collections.Counter(r['curation_exclusion'] for r in held)),curated_all=summarize(retained),new_events_only=summarize(fresh),existing_event_new_contexts=summarize(old),review_sample=len(reviews),training=False,all_frames=2787,seeds=3,unknown_never_negative=True,independent_test=False);c.save(c.OUT/'summary.json',summary);print('CURATION COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
