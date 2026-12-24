from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'frozen_validation_v96'));import common96 as parent
save=parent.save;sha=parent.sha;write=parent.write;module=parent.module

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=parent.verify();old=json.loads((ROOT/'three_tracker_comparison_v93/results/plan.json').read_text());complete=json.loads((parent.OUT/'forward_complete.json').read_text());assert complete['selected']==p['selected'];files=[]
 for row in complete['completed']:
  for r in row['files']:assert sha(r['path'])==r['sha256'];files.append(r)
 caches=[dict(sequence=s,path=str(parent.OUT/'cache'/f'{s}.npz'),sha256=sha(parent.OUT/'cache'/f'{s}.npz')) for s in p['selected']]
 d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=p['selected'],data_root=p['data_root'],excluded=p['excluded'],methods=p['methods']+['Official_ByteTrack'],parent_plan_sha256=sha(parent.OUT/'plan.json'),parent_predictions=files,cache=caches,official=old['official'],evaluation='Exactly V96 native TrackEval, DO_PREPROC=False,full2649frames,no simple metric averaging. Copy all4frozen V82/V95 outputs unchanged and reproduce their native metrics exactly; independent IDTP checks for15scene-method combinations.',settings='Reuse V93 official settings unchanged:track_thresh0.6,birth0.7,match_thresh0.9,track_buffer30,mot20=False,constructor FPS from seqinfo. Feed original-pixel cached float32 Nx5 YOLO detections from V96; img_info=img_size=(H,W) so scale1; no postfilter by area/aspect, no rounding. Reset official IDs/state each scene. Do not retrain or tune anything.',scope='Frozen official reference comparison on three sequences ALREADY evaluated by V96. Not a second independent test; no settings chosen from either result. Same detector inputs, but official outputs Kalman boxes while V82/V95 output observation boxes. Full tracker/system comparison, not a Kalman-only causal ablation. No runtime comparison because V82/V95 outputs are reused.',before_official_replay=True,prior_official_plan_sha256=sha(ROOT/'three_tracker_comparison_v93/results/plan.json'),layout_sha256=sha(parent.OUT/'layout.json'),parent_metrics_sha256=sha(parent.OUT/'tracking/external/metrics.csv'),code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common97.py','replay97.py','evaluate97.py']})
 save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 parent.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(parent.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(ROOT/'three_tracker_comparison_v93/results/plan.json')==p['prior_official_plan_sha256'];assert sha(parent.OUT/'layout.json')==p['layout_sha256'];assert sha(parent.OUT/'tracking/external/metrics.csv')==p['parent_metrics_sha256']
 for r in p['parent_predictions']+p['cache']:assert sha(r['path'])==r['sha256']
 for f,h in p['official']['sources'].items():assert sha(f)==h
 assert sha(ROOT/'official_replay/run.py')==p['official']['loader_sha256']
 for f,h in p['code'].items():assert sha(H/f)==h
 assert not set(p['selected'])&set(p['excluded']);return p
