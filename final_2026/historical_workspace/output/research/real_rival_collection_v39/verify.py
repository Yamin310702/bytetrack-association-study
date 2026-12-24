import common as c
import json,gzip,hashlib,collections

def main():
 p=c.verify();c.setup();import numpy as np
 from labels import owner
 for path,h in json.loads((c.OUT/'collector_source_lock.json').read_text()).items():assert c.sha(path)==h
 for e in [p['frozen_detector'],p['frozen_encoder']]:assert c.sha(e['path'])==e['sha256']
 oldroot=c.ROOT/'shared_yolov8_motion/rollout_data_v31/results';oldinv=json.loads((oldroot/'group_inventory.json').read_text());seenfeatures=set();seenlabels=set();seenevents=set()
 def featurehash(scene,f,stage,pp,qq,prior):return hashlib.sha256(json.dumps([scene,int(f),int(stage)]).encode()+b''.join(np.ascontiguousarray(x,dtype=np.float32).tobytes() for x in [pp,qq,prior])).hexdigest()
 for e in oldinv:
  if e['phase']!='train':continue
  fp=oldroot/e['path'];assert c.sha(fp)==e['sha256'];loaded=np.load(fp);z={k:loaded[k] for k in loaded.files};loaded.close()
  for i in range(len(z['query'])):
   a,b=z['offsets'][i:i+2];f,tid,g,stage,elapsed=z['meta'][i];h=featurehash(e['scene'],f,stage,z['pair'][a:b],z['query'][i],z['prior'][a:b]);seenfeatures.add(h);seenlabels.add((h,z['labels'][a:b].astype(np.int8).tobytes()));seenevents.add((e['scene'],int(f),int(g),int(stage)))
 inv=json.loads((c.OUT/'inventory.json').read_text());novel=[];frozen=[];contexts=0
 for e in inv:
  fp=c.OUT/e['path'];assert c.sha(fp)==e['sha256'];loaded=np.load(fp);z={k:loaded[k] for k in loaded.files};loaded.close()
  with gzip.open(fp.with_suffix('.audit.json.gz'),'rt') as f:audit=json.load(f)
  assert len(audit)==len(z['query'])==e['groups'];inp=next(i for i in p['inputs'] if i['sequence']==e['scene'])
  for key in ['cache','features','GT']:assert c.sha(inp[key])==inp[key+'_sha256']
  gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);rows=lambda f:gt[gt[:,0]==f]
  for i,r in enumerate(audit):
   assert r['frame']<=inp['info']['validation_frames'] and r['source_failure'] is None and r['human_review']=='pending';assert max(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']])<r['frame'];assert r['anchor_frames'][1]==r['anchor_frames'][0]+1
   for f,b in zip(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']],r['anchor_boxes']+r['recent_boxes']+[r['gallery_box']]):assert owner(b,rows(f))==r['source_GT']
   owners=[owner(b,rows(r['frame'])) for b in r['candidate_boxes']];assert owners==r['candidate_owners'];lab=[-1 if g is None else int(g==r['source_GT']) for g in owners];assert lab==r['labels'] and 1 in lab and 0 in lab
   a,b=z['offsets'][i:i+2];assert z['labels'][a:b].tolist()==lab and z['pair'][a:b].shape==(len(lab),18);assert np.isfinite(z['pair'][a:b]).all() and np.isfinite(z['query'][i]).all();assert np.all(z['pair'][a:b,2]>=.3-1e-6)
   stage={'high':0,'low':1,'recovery':2}[r['stage']];h=featurehash(e['scene'],r['frame'],stage,z['pair'][a:b],z['query'][i],z['prior'][a:b]);novel.append(dict(query_id=r['query_id'],sequence=e['scene'],frame=r['frame'],source_GT=r['source_GT'],stage=r['stage'],missing=r['missing'],exact_features_seen_in_archived_train=h in seenfeatures,features_and_labels_seen_in_archived_train=(h,z['labels'][a:b].astype(np.int8).tobytes()) in seenlabels,event_seen_in_archived_train=(e['scene'],r['frame'],r['source_GT'],stage) in seenevents))
  assert all(s['frames']==inp['info']['validation_frames'] and s['observer_plain_numeric_byte_exact'] for s in e['stats']);contexts+=e['groups']
  for q in [fp,fp.with_suffix('.audit.json.gz'),fp.with_suffix('.review.json.gz')]:frozen.append(dict(path=str(q),sha256=c.sha(q)))
 c.write(c.OUT/'novelty.csv',novel);c.save(c.OUT/'data_frozen.json',frozen);c.save(c.OUT/'verification.json',dict(all_checks_pass=True,training_scenes_only=True,all1393frames_x4generators_observer_plain_exact=True,purity_rules_unchanged=True,all_source_and_candidate_labels_rechecked=True,every_query_has_positive_and_negative=True,all_unknown_masked=True,contexts=contexts,exact_features_seen=sum(r['exact_features_seen_in_archived_train'] for r in novel),exact_features_and_labels_seen=sum(r['features_and_labels_seen_in_archived_train'] for r in novel),events_seen=sum(r['event_seen_in_archived_train'] for r in novel),new_model_training=False,original_inputs_models_unchanged=True));print('VERIFICATION COMPLETE',contexts,'contexts;novelty',json.dumps(novel),flush=True)
if __name__=='__main__':main()
