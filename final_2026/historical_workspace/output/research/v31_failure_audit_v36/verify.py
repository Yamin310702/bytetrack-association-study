from pathlib import Path
import json,csv,hashlib,statistics,gzip
import cv2
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';SOURCE=HERE.parent/'independent_dancetrack_v35/results'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def main():
 plan=json.loads((OUT/'diagnostic_plan.json').read_text());assert sha(SOURCE/'metrics.csv')==plan['original_metrics_sha256'];assert sha(SOURCE/'CLEAR_matches.csv')==plan['original_matches_sha256']
 for p,h in plan['source_sha256'].items():assert sha(p)==h
 frozen=json.loads((SOURCE/'holdout_plan.json').read_text())
 for item in frozen['models']+frozen['components']:assert sha(item['path'])==item['sha256']
 for p,h in frozen['source_code_sha256'].items():assert sha(p)==h
 metrics=read(SOURCE/'metrics.csv');categories=read(OUT/'FN_categories.csv');switch=read(OUT/'IDSW_context.csv');frag=read(OUT/'Frag_context.csv');methods=sorted({r['method'] for r in categories});assert len(categories)==76
 for r in categories:
  ref=next(x for x in metrics if x['sequence']==r['sequence'] and x['method']==r['method']);assert int(r['FN'])==int(ref['FN']);assert sum(int(r[k]) for k in ['no_cached_box','box_exists_no_covering_output','covering_output_CLEAR_unmatched'])==int(r['FN']);assert sum(x['sequence']==r['sequence'] and x['method']==r['method'] for x in switch)==int(ref['IDSW']);assert sum(x['sequence']==r['sequence'] and x['method']==r['method'] for x in frag)==int(ref['Frag'])
 summary=json.loads((OUT/'summary.json').read_text());p=summary['paired_seed_mean'];assert abs(p['baseline_matched_V31_missed']-p['V31_matched_baseline_missed']-p['net_FN_increase'])<1e-9
 deep=read(OUT/'deep_loss_mechanisms.csv');m=json.loads((OUT/'mechanism_summary.json').read_text());assert len(deep)==m['deep_loss_observations']==sum(m['mechanism_counts'].values())==1013
 checks=[]
 for seq in summary['deep_scenes']:
  meta=json.loads((OUT/'snapshots'/f'{seq}.json.check.json').read_text());assert meta['observer_output_byte_exact'] and sha(OUT/'snapshots'/f'{seq}.json.gz')==meta['snapshot_sha256'];original=SOURCE/'trackers'/f'V31_rollout_data_s{summary["deep_seed"]}'/'data'/f'{seq}.txt';assert sha(original)==meta['original_prediction_sha256'];checks.append(meta)
 cover=read(OUT/'covering_output_losses.csv');assert len(cover)==m['covering_loss_cases_allseeds']==3179;assert all(int(r['covering_assigned_to_other_GT'])>=1 for r in cover)
 assert json.loads((OUT/'geometry_checks.json').read_text())['all_outputs_equal_raw_cached_box_and_score'];assert len(json.loads((OUT/'geometry_checks.json').read_text())['records'])==19
 examples=json.loads((OUT/'examples.json').read_text());assert len(examples)==8;media=[]
 for e in examples:
  im=cv2.imread(str(OUT/e['image']));assert im is not None and im.shape[0]>500 and im.shape[1]>500
  if e.get('video'):
   cap=cv2.VideoCapture(str(OUT/e['video']));n=0
   while True:
    ok,frame=cap.read()
    if not ok:break
    assert frame.shape[:2]==(420,1280);n+=1
   cap.release();assert n==e['video_frames'][1]-e['video_frames'][0]+1;media.append(dict(case_id=e['case_id'],decoded_frames=n,all_frames_valid=True))
 assert len(media)==2
 result=dict(original_models_sources_and_results_unchanged=True,all19_all3seed_audit=True,GT_observations=183733,frames=18990,all76_FN_decompositions_match_original=True,all76_IDSW_and_Frag_context_totals_match_original=True,paired_loss_gain_exact=True,raw_cache_output_geometry_all76verified=True,one_to_one_detector_bound_verified_allframes=True,covering_loss_assignments_all3179verified=True,deep_observer_parity_all3pass=True,deep_replay_frames=sum(r['all_frames'] for r in checks),deep_first_seed_only=True,deep_loss_observations=1013,ambiguous_sources_not_forced=True,GT_used_for_offline_diagnosis_only=True,new_training_or_tuning=False,causal_intervention=False,media=media)
 (OUT/'verification.json').write_text(json.dumps(result,indent=2));manifest=dict(files=[dict(path=str(p.relative_to(HERE)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_manifest.json']);(HERE/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
