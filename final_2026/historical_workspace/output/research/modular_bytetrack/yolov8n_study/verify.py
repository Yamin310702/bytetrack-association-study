"""Shared-input, original-pixel, frozen-module, metric and official wrapper checks."""
import csv,json,sys
from pathlib import Path
import numpy as np
import importlib.util
spec=importlib.util.spec_from_file_location('y8_verification_runner',Path(__file__).resolve().parent/'run.py');r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
HERE=r.HERE;OUT=r.OUT;PROJECT=r.PROJECT;ROOT=r.ROOT

def main():
 plan=json.loads((OUT/'plan.json').read_text());split=json.loads((r.c.ARCHIVE/'split_info.json').read_text());metrics=list(csv.DictReader((OUT/'metrics.csv').open()));assert len(metrics)==40
 oldplan=json.loads((PROJECT/'results/plan.json').read_text())
 for name in ['modular_tracker.py','kalman.py','assignment.py']:assert r.sha(PROJECT/name)==oldplan['source_sha256'][name]
 for path,digest in plan['source_sha256'].items():assert r.sha(Path(path))==digest
 for name,q in plan['official']['sources'].items():assert r.sha(ROOT/'official_replay/vendor'/(name+'.py'))==q['sha256']
 manifest=json.loads((OUT/'detector_provenance.json').read_text());signature=manifest['signature'];assert r.sha(HERE/'weights/yolov8n.pt')==signature['weights_sha256'];assert r.sha(HERE/'detect.py')==signature['adapter_sha256'];frames=0
 for scene,info in split.items():
  cache=OUT/'cache'/(scene+'.npz');meta=json.loads(cache.with_suffix('.json').read_text());assert r.sha(cache)==meta['cache_sha256'] and meta['signature']==signature
  with np.load(cache) as f:b,offsets,ids=f['boxes'],f['offsets'],f['class_ids']
  assert len(offsets)==info['validation_frames']+1 and offsets[0]==0 and offsets[-1]==len(b) and np.all(np.diff(offsets)>=0);assert b.shape[1]==5 and len(ids)==len(b) and (ids==0).all() and np.isfinite(b).all() and (b[:,2:4]>b[:,:2]).all() and np.all(b[:,4]>=.1);assert np.all(b[:,[0,2]]<=info['width']+1e-3) and np.all(b[:,[1,3]]<=info['height']+1e-3)
  previous=json.loads((ROOT/'neural_recovery_reid/results/features'/(scene+'.json')).read_text());assert meta['image_hashes']==previous['image_hashes'];frames+=info['validation_frames']
  for method in r.METHODS:
   path=OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');record=json.loads(path.with_suffix('.json').read_text());assert r.sha(path)==record['prediction_sha256'] and record['cache_sha256']==meta['cache_sha256']
 assert frames==2652
 for method in r.METHODS:
  rows=[q for q in metrics if q['variant']==method];total=next(q for q in rows if q['sequence']=='COMBINED_SEQ');rr=[q for q in rows if q['sequence']!='COMBINED_SEQ']
  for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN','low_visibility_gt','low_visibility_matched']:assert int(total[k])==sum(int(q[k]) for q in rr)
  tp,fp,fn=[int(total[k]) for k in ['IDTP','IDFP','IDFN']];assert abs(float(total['IDF1'])-200*tp/(2*tp+fp+fn))<1e-8
  assert abs(float(total['MOTA'])-100*(1-(int(total['FP'])+int(total['FN'])+int(total['IDSW']))/(tp+fn)))<1e-8
 switches=list(csv.DictReader((OUT/'id_switch_events.csv').open()))
 for q in metrics:assert int(q['IDSW'])==sum(s['variant']==q['variant'] and (q['sequence']=='COMBINED_SEQ' or s['sequence']==q['sequence']) for s in switches)
 coverage=list(csv.DictReader((OUT/'detection_coverage.csv').open()))
 for q in coverage:
  ref=next(z for z in metrics if z['sequence']==q['sequence'] and z['variant']=='D_two_stage');assert int(q['D_FN_no_detection_support'])+int(q['D_FN_with_detection_support'])==int(ref['FN'])
 # Original-pixel official adapter versus explicitly scaled coordinates: scale2 exactly reversible.
 scene=next(iter(split));info=split[scene]
 with np.load(OUT/'cache'/(scene+'.npz')) as f:b,offsets=f['boxes'],f['offsets']
 outputs=[]
 for scale in [1.,2.]:
  tracker=r.official_tracker(info['fps']);rows=[]
  for frame,(aa,zz) in enumerate(zip(offsets[:-1][:10],offsets[1:][:10],strict=True),1):
   inp=b[aa:zz].astype(np.float32,copy=True);inp[:,:4]*=scale;obs=tracker.update(inp,[info['height'],info['width']],[int(info['height']*scale),int(info['width']*scale)])
   for t in obs:rows.append([frame,t.track_id,*t.tlwh,float(t.score)])
  outputs.append(np.array(rows))
 assert np.array_equal(outputs[0],outputs[1])
 tracker=r.official_tracker(30);box=np.array([[20.,30.,60.,100.,.9]],dtype=np.float32);obs=r.official_update(tracker,box,dict(height=1080,width=1920));assert len(obs)==1 and np.allclose(obs[0].tlbr,box[0,:4])
 checks=json.loads((OUT/'checks.json').read_text());checks.update(all35_prediction_cache_hashes_verified=True,all2652_images_match_prior_experiments=True,all_own_tracking_modules_unchanged=True,official_source_hashes_verified=True,all_metric_count_sums_IDF1_MOTA_verified=True,all_IDSW_events_reconstructed=True,D_FN_coverage_partition_verified=True,official_scale1_vs_explicit_scale2_exact=True,no_coordinate_double_scaling=True)
 r.c.m.study.save_json(OUT/'verification_checks.json',checks);print('PASS',checks)
if __name__=='__main__':main()
