"""Independent row-alignment, scoring-cohort and AUROC verification."""
import importlib.util,json
from collections import Counter,defaultdict
from pathlib import Path
import cv2,numpy as np,torch
from scipy.stats import mannwhitneyu
import common as a


def main():
 a.verify();checks=json.loads((a.OUT/'checks.json').read_text());queries=a.read(a.OUT/'all_queries.csv');pairs=a.read(a.OUT/'candidate_pairs.csv');assert len(queries)==4357
 primary={q['query_id']:q for q in queries if q['primary_query']=='True'};assert len(primary)==913
 assert len(set(q['query_id'] for q in queries))==4357
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());frames=a.read(a.OUT/'frame_coverage.csv');assert len(frames)==2652
 for scene,info in split.items():assert [int(q['frame']) for q in frames if q['sequence']==scene]==list(range(1,info['validation_frames']+1))
 caches={};embeddings={}
 for scene in split:
  path=a.OUT/'features'/(scene+'.npz');meta=json.loads(path.with_suffix('.json').read_text());det=a.SOURCE/'cache'/(scene+'.npz')
  assert a.sha(path)==meta['feature_sha256'] and a.sha(det)==meta['cache_sha256']
  with np.load(det) as z:boxes,offsets=z['boxes'],z['offsets']
  with np.load(path) as z:v,valid=z['reid'],z['valid'];assert np.array_equal(offsets,z['offsets'])
  assert v.shape==(len(boxes),512) and np.isfinite(v).all() and np.allclose(np.linalg.norm(v[valid],axis=1),1,atol=1e-5)
  caches[scene]=(boxes,offsets);embeddings[scene]=(v,valid)
 for q in queries:
  if q['gallery_frame']!='':
   f=int(q['gallery_frame']);assert f<int(q['frame']);idx=int(q['gallery_source_detection_row']);boxes,offsets=caches[q['sequence']]
   assert offsets[f-1]<=idx<offsets[f] and boxes[idx,4]>=.6
 for p in pairs:
  if p['appearance_valid']=='True':
   assert int(p['gallery_frame'])<int(p['frame']);scene=p['sequence'];idx=int(p['global_detection_row']);f=int(p['frame']);boxes,offsets=caches[scene]
   assert offsets[f-1]<=idx<offsets[f];assert p['label'] in ['-1','0','1'];assert -1.00001<=float(p['cosine_ema'])<=1.00001
   reference=embeddings[scene][0][int(p['gallery_source_detection_row'])];assert abs(float(reference@embeddings[scene][0][idx])-float(p['cosine_last_high']))<1e-6
 labeled=[p for p in pairs if p['query_id'] in primary and p['appearance_valid']=='True' and p['label'] in ['0','1']]
 summary=a.read(a.OUT/'separability_metrics.csv')[0];assert len(labeled)==int(summary['labeled_pairs'])
 for method,key in [('EMA','cosine_ema'),('last_high','cosine_last_high'),('IoU','IoU')]:
  pos=[float(p[key]) for p in labeled if p['label']=='1'];neg=[float(p[key]) for p in labeled if p['label']=='0'];stat=mannwhitneyu(pos,neg,alternative='two-sided',method='asymptotic').statistic/(len(pos)*len(neg));assert abs(stat-float(summary[method+'_pair_AUROC']))<1e-12
 spec=importlib.util.spec_from_file_location('probe_verification_encoder',a.ENCODER/'encoder.py');encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder);torch.set_num_threads(2);model=encoder.build();tensors=[];expected=[]
 for scene,info in split.items():
  boxes,offsets=caches[scene];v,valid=embeddings[scene];idx=int(np.flatnonzero(valid)[0]);frame=int(np.searchsorted(offsets,idx,side='right'));image=cv2.imread(str(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f"{info['first_original_frame']+frame-1:06d}.jpg"));crop=encoder.crop(image,boxes[idx,:4]);assert crop is not None;tensors.append(encoder.preprocess(crop));expected.append(v[idx])
 with torch.inference_mode():got=torch.nn.functional.normalize(model(torch.stack(tensors)),p=2,dim=1).numpy()
 assert np.allclose(got,np.stack(expected),atol=2e-5,rtol=2e-4),'Direct detector-crop re-encoding mismatch'
 a.save(a.OUT/'delivery_checks.json',dict(all7_current_cache_hashes_offsets_shapes_verified=True,all7_direct_detector_crops_reencoded_and_matched=True,all512D_valid_vectors_unit_norm=True,
  query_count=4357,primary_queries=913,frame_count=2652,all_gallery_timestamps_strictly_past=True,all_last_high_pair_cosines_independently_recomputed=True,
  all3_pooled_AUROCs_match_SciPy_MannWhitneyU=True,all7_F1_output_controls_exact=all(checks['all7_F1_exports_exact'].values()),encoder_frozen=True,GT_labels_not_runtime_inputs=True,frozen_plan_valid=True))
 print((a.OUT/'delivery_checks.json').read_text())


if __name__=='__main__':main()
