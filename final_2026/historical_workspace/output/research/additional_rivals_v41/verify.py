import common as c
import json,gzip,hashlib,collections,csv

def main():
 plan=c.verify();c.setup();import numpy as np
 from labels import owner
 ready=json.loads((c.OUT/'ready_inputs.json').read_text());inv=json.loads((c.OUT/'inventory.json').read_text());frozen=[];allrows=[];nframes=0;fullframes=0
 lock=json.loads((c.OUT/'runtime_source_lock.json').read_text())
 for path,h in lock['source_sha256'].items():assert c.sha(path)==h
 for e in [plan['frozen_detector'],plan['frozen_encoder']]:assert c.sha(e['path'])==e['sha256']
 for e in ready:
  scene=e['sequence'];assert c.sha(e['cache'])==e['cache_sha256']==e['features_sha256'];meta=json.loads(c.Path(e['cache']).with_suffix('.json').read_text());assert meta['GT_read'] is False and meta['new_start']==e['collection_start_original'];loaded=np.load(e['cache']);z={k:loaded[k] for k in loaded.files};loaded.close();pre=np.load(e['prefix_cache']);pv=np.load(e['prefix_features'])['reid'];nb=len(pre['boxes']);start=e['collection_start_original'];assert z['boxes'][:nb].tobytes()==pre['boxes'].tobytes() and z['reid'][:nb].tobytes()==pv.tobytes();assert z['offsets'][:start].tobytes()==pre['offsets'].tobytes();assert len(z['offsets'])==e['info']['validation_frames']+1;assert np.isfinite(z['boxes']).all() and np.isfinite(z['reid']).all();norm=np.sqrt(np.sum(z['reid'].astype(np.float64)**2,axis=1));assert np.all((norm==0)|(abs(norm-1)<1e-5));assert len(meta['images'])==meta['new_frames'];assert [r['original_frame'] for r in meta['images']]==list(range(start,e['info']['validation_frames']+1));chain=hashlib.sha256()
  for r in meta['images']:
   path=c.Path(e['images'])/f'{r["original_frame"]:06d}.jpg';assert c.sha(path)==r['image_sha256'];chain.update(bytes.fromhex(r['image_sha256']))
  assert chain.hexdigest()==meta['image_sha256_chain'];assert all(r['detector_max_abs']<=.001 and r['descriptor_max_abs']<=1e-5 for r in meta['prefix_parity']);nframes+=meta['new_frames'];fullframes+=meta['frames'];assert c.sha(e['GT'])==e['GT_sha256'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);byf={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])}
  path=c.OUT/'groups'/f'train_{scene}.npz';entry=next(i for i in inv if i['scene']==scene);assert c.sha(path)==entry['sha256'];loaded=np.load(path);a={k:loaded[k] for k in loaded.files};loaded.close()
  with gzip.open(path.with_suffix('.audit.json.gz'),'rt') as h:rows=json.load(h)
  assert len(rows)==len(a['query'])==entry['groups']
  for j,r in enumerate(rows):
   assert start<=r['frame']<=e['info']['validation_frames'] and r['original_frame']==r['frame'];assert all(f<r['frame'] for f in r['anchor_frames']+r['recent_frames']+[r['gallery_frame']]);assert r['anchor_frames'][1]==r['anchor_frames'][0]+1
   for f,b in zip(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']],r['anchor_boxes']+r['recent_boxes']+[r['gallery_box']]):assert owner(b,byf[f])==r['source_GT']
   owners=[owner(b,byf[r['frame']]) for b in r['candidate_boxes']];assert owners==r['candidate_owners'];labels=[-1 if g is None else int(g==r['source_GT']) for g in owners];assert labels==r['labels'] and 1 in labels and 0 in labels;lo,hi=a['offsets'][j:j+2];assert a['labels'][lo:hi].tolist()==labels and a['pair'][lo:hi].shape==(len(labels),18);assert np.isfinite(a['pair'][lo:hi]).all() and np.isfinite(a['query'][j]).all();assert np.all(a['pair'][lo:hi,2]>=.3-1e-6);allrows.append(r)
  with gzip.open(path.with_suffix('.review.json.gz'),'rt') as h:review=json.load(h)
  assert all(start<=r['frame']<=e['info']['validation_frames'] for r in review);assert all(s['observer_plain_numeric_byte_exact'] and s['frames']==e['info']['validation_frames'] for s in entry['stats'])
  for path in [c.Path(e['cache']),path,path.with_suffix('.audit.json.gz'),path.with_suffix('.review.json.gz')]:frozen.append(dict(path=str(path),sha256=c.sha(path)))
 assert nframes==1394 and fullframes==2787
 # Scene/frame/source/stage event novelty relative to all archived V31 training windows and V39.
 oldroot=c.ROOT/'shared_yolov8_motion/rollout_data_v31/results';seen=set()
 for e in json.loads((oldroot/'group_inventory.json').read_text()):
  if e['phase']!='train':continue
  meta=np.load(oldroot/e['path'])['meta'];seen|={(e['scene'],int(row[0]),int(row[2]),int(row[3])) for row in meta}
 for r in json.loads((c.ROOT/'real_rival_collection_v39/results/all_review_records.json').read_text()):
  if r['kind']=='auto':seen.add((r['sequence'],r['frame'],r['source_GT'],{'high':0,'low':1,'recovery':2}[r['stage']]))
 novelty=[dict(query_id=r['query_id'],sequence=r['sequence'],frame=r['frame'],source_GT=r['source_GT'],stage=r['stage'],missing=r['missing'],event_previously_in_archived_train=(r['sequence'],r['frame'],r['source_GT'],{'high':0,'low':1,'recovery':2}[r['stage']]) in seen) for r in allrows];assert all(not r['event_previously_in_archived_train'] for r in novelty);c.write(c.OUT/'novelty.csv',novelty);c.save(c.OUT/'data_frozen.json',frozen);c.save(c.OUT/'verification.json',dict(all_checks_pass=True,new_extracted_frames=nframes,full_replayed_frames_each_generator=fullframes,generators=4,all_prefix_arrays_numeric_byte_exact=True,prefix_detector_and_encoder_parity_pass=True,all_new_image_hashes_checked=True,all_new_descriptor_norms_checked=True,every_auto_query_has_same_and_different=True,all_auto_GT_owners_and_source_history_rechecked=True,all_unknowns_masked=True,all_queries_inside_new_training_windows=True,new_contexts=len(allrows),all_events_absent_archived_V31_and_V39=True,observer_plain_outputs_exact_every_frame=True,original_models_weights_inputs_unchanged=True,GT_not_read_for_extraction_or_tracking_decisions=True,training=False,independent_test=False));print('VERIFIED1394NEWFRAMES',len(allrows),'natural rival contexts',flush=True)
if __name__=='__main__':main()
