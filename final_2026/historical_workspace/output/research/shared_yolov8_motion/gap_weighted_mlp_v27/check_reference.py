"""Independent NumPy2 GT-free training exposure and weight verification."""
import settings_gap as s
import json,collections
assert int(s.np.__version__.split('.')[0])>=2
frozen=json.loads((s.OUT/'gap_weights.json').read_text());counts=collections.Counter();scene_rows=[];samples=collections.Counter()
for scene,info in s.split('train').items():
 assert s.digest(s.cache_path('train',scene))==frozen['training_cache_sha256'][scene];z=s.np.load(s.cache_path('train',scene));t=s.Tracker(info['fps'],0,None);cc=collections.Counter()
 for f in range(1,info['validation_frames']+1):
  for tr in t.tracks:
   if tr.confirmed and len(tr.history)>=5 and 1<=f-tr.last_seen<=8:cc[f-tr.last_seen]+=1
  b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]];t.update(b,s.np.zeros((len(b),64),s.np.float32))
 counts.update(cc);scene_rows.append(dict(scene=scene,counts=dict(cc)))
assert {str(g):counts[g] for g in range(1,9)}==frozen['all_elapsed_counts']
for row in json.loads((s.OUT/'data_inventory.json').read_text()):
 if row['phase']=='train':
  assert s.digest(s.OUT/row['path'])==row['sha256'];z=s.np.load(s.OUT/row['path']);samples.update(map(int,z['meta'][:,4]))
for g in s.GAPS:
 actual=(counts[g]/sum(counts[h] for h in s.GAPS))/(samples[g]/sum(samples.values()));assert abs(actual-frozen['weights'][str(g)])<1e-14
s.save(s.OUT/'reference_checks.json',dict(numpy_version=s.np.__version__,independent_all3_training_scene_gap_counts_exact=True,independent_weight_formula_exact=True,training_detections_unchanged=True,no_GT_in_reference_rollout_and_no_validation_evaluation_for_weights=True,scene_counts=scene_rows));print('INDEPENDENT TRAIN EXPOSURE AND WEIGHTS EXACT')
