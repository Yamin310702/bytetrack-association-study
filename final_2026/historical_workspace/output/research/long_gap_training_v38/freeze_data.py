import common as c
import json,gzip,hashlib,collections
import numpy as np
from labels import owner

def main():
 plan=c.verify();inputs={(r['phase'],r['sequence']):r for r in plan['inputs']};seen={p:set() for p in ['train','validation']};counts={p:collections.Counter() for p in seen};files=[];inventory_details=[]
 train_scenes={r['sequence'] for r in plan['inputs'] if r['phase']=='train'};val_scenes={r['sequence'] for r in plan['inputs'] if r['phase']=='validation'};assert not train_scenes&val_scenes
 old=json.loads(c.Path(plan['old_inventory']).read_text());assert sum(r['groups'] for r in old if r['phase']=='train')==20192 and sum(r['groups'] for r in old if r['phase']=='validation')==2577
 for r in old:
  p=c.V31/'results'/r['path'];assert c.sha(p)==r['sha256'];files.append(dict(kind='old',phase=r['phase'],path=str(p),sha256=r['sha256']))
 for kind in ['long','aug','jitter']:
  inv=json.loads((c.OUT/f'{kind}_inventory.json').read_text())
  for r in inv:
   inp=inputs[r['phase'],r['scene']];info=inp['info'];p=c.OUT/r['path'];assert c.sha(p)==r['sha256'];z=np.load(p);assert len(z['query'])==r['groups'];assert all(s['observer_plain_numeric_byte_exact'] for s in r['stats']);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);byf={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};memo={}
   def rows(f):
    assert 1<=f<=info['validation_frames'];return byf.get(info['first_original_frame']+f-1,np.empty((0,9)))
   def own(f,b):
    key=(f,np.asarray(b,float).tobytes())
    if key not in memo:memo[key]=owner(b,rows(f))
    return memo[key]
   with gzip.open(p.with_suffix('.audit.json.gz'),'rt') as h:audits=json.load(h)
   assert len(audits)==r['groups']
   for i,a in enumerate(audits):
    f=a['frame'];anchor=a['source_GT'];assert a['anchor_frames'][1]==a['anchor_frames'][0]+1;assert all(own(ff,b)==anchor and ff<f for ff,b in zip(a['anchor_frames'],a['anchor_boxes']));assert all(own(ff,b)==anchor and ff<f for ff,b in zip(a['recent_frames'],a['recent_boxes']));assert a['gallery_frame']<f and own(a['gallery_frame'],a['gallery_box'])==anchor;current=rows(f);assert ((current[:,1]==anchor)&(current[:,6]!=0)&(current[:,7]==1)).sum()==1
    lo,hi=z['offsets'][i:i+2];lab=z['labels'][lo:hi];actual=np.array([-1 if own(f,b) is None else int(own(f,b)==anchor) for b in a['candidate_boxes']],np.int8);np.testing.assert_array_equal(lab,actual);assert (lab>=0).any() and set(lab.tolist())<=set([-1,0,1]);assert 2<=int(z['meta'][i,4])<=4;assert abs(float(z['query'][i,0])*info['fps']-(int(z['meta'][i,4])+1))<1e-5;assert np.all(z['pair'][lo:hi,12]==0)
    if not (lab==1).any():owners=[own(f,b) for b in a['all_gate_boxes']];assert all(g is not None and g!=anchor for g in owners)
    arrays=[z['pair'][lo:hi],z['query'][i],z['prior'][lo:hi],lab];assert all(np.isfinite(x).all() for x in arrays);key=hashlib.sha256(json.dumps([r['scene'],f,anchor]).encode()+b''.join(np.ascontiguousarray(x).tobytes() for x in arrays)).hexdigest();assert key not in seen[r['phase']];seen[r['phase']].add(key)
   counts[r['phase']][kind]+=r['groups'];inventory_details.append(dict(kind=kind,phase=r['phase'],scene=r['scene'],groups=r['groups'],positive_queries=r['positive_queries'],no_match_queries=r['no_match_queries'],mixed_queries=r['mixed_queries']));files.append(dict(kind=kind,phase=r['phase'],path=str(p),sha256=r['sha256']))
 for r in plan['inputs']:assert c.sha(r['cache'])==r['cache_sha256'] and c.sha(r['features'])==r['features_sha256'] and c.sha(r['GT'])==r['GT_sha256']
 manifest=dict(old_counts=dict(train=20192,validation=2577),new_counts={p:dict(v) for p,v in counts.items()},new_totals={p:sum(v.values()) for p,v in counts.items()},details=inventory_details,files=files,unknown_never_negative=True,mixed_crop_filter_unchanged=True,deduplicated_across_new_sources=True,train_validation_scenes_disjoint=True,all_labels_rechecked=True,all_collector_observer_plain_outputs_exact=True,cached_detections_features_GT_unchanged=True,new_images=0,new_people_claim=False,training_budget=dict(models=6,epochs_each=20,updates_each=2880))
 c.save(c.OUT/'training_data_manifest.json',manifest);names=['training_data_manifest.json','long_inventory.json','aug_inventory.json','jitter_inventory.json'];c.save(c.OUT/'data_lock.json',{name:c.sha(c.OUT/name) for name in names});print(json.dumps(manifest['new_counts'],indent=2));print('ALL NEW LABELS RECHECKED;DATA FROZEN',manifest['new_totals'],flush=True)
if __name__=='__main__':main()
