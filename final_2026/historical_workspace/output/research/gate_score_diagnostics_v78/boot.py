from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;V77=ROOT/'temporal_overlap_recovery_v77';V76=ROOT/'continuation_safety_veto_v76';V74=ROOT/'safe_recovery_enrichment_v74';OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(V74))
import common as c
v77=c.module('v78_frozen_v77',V77/'boot.py')
sys.path.insert(0,str(HERE))
save=c.save;write=c.write;sha=c.sha;module=c.module
def read(path):
 import csv
 with path.open() as h:return list(csv.DictReader(h))
def freeze():
 p=v77.verify();checkpoints=[]
 for arm in ['V76','temporal','context']:
  for seed in p['seeds']:
   for kind in ['selected','minimum_BCE','epoch60']:
    root=V76/'results' if arm=='V76' else V77/'results';folder=root/'models'/f's{seed}' if arm=='V76' else root/'models'/arm/f's{seed}'
    path=folder/'best.pt' if kind=='selected' else (root/'training_diagnostics'/f's{seed}'/('diagnostic_min_validation_loss.pt' if kind=='minimum_BCE' else 'trained_epoch60.pt')) if arm=='V76' else folder/('diagnostic_min_BCE.pt' if kind=='minimum_BCE' else 'trained_epoch60.pt')
    checkpoints.append(dict(arm=arm,seed=seed,kind=kind,path=str(path),sha256=sha(path)))
 d=dict(task='Read-only V71 gate coverage and frozen validation score distributions',seeds=p['seeds'],settings_changed=False,training=False,no_V67_access=True,gate_scope='04/05/11 suffix selection windows, with prefix state carried;09/13 archived comparison windows reported separately. Frozen V71 only. Current marked pedestrian GT with cachedscore>=.1 and unique conservative owner at IoU>=.5. Prior source anchored by first consecutive2clean owners; latest unique anchored source; recent2+gallery must still agree. Source/cached-target opportunity denominators explicitly exclude missing/expired/drifted/score-gap-ineligible sources. Main gate count is frame/GT-level: all eligible clean target boxes fail originalIoU. Separate raw edge count. Precompetition potential, not proof that gate removal causes a safe recovery.',gaps='Observation gap=f-last_seen-1; report frames and seconds,not physical occlusion. Separately annotation-derived visibility-return episodes: consecutive valid GT rows visibility<.5 followed byvisibility>=.5 with no annotation-frame discontinuity. Report subset sizes and N/A if no eligible opportunity.',late_scope='Record original V74 proposal admission and chosen pairs on unchanged V71 states,return no actions. V77 veto cannot create a proposal or override frozen V74 selection. Original V71 gate failure is not always failure of V74 relaxed late gate.',scores='Same269selection contexts/labels on04/05/11, including11unlabelled safe targets; distribution groups safe1,defer-risk1,other safe0,unknown. Separate semantic same-person/different-person from safe-outcome target. Frozen selectedfallback, previously archived minimum-BCE diagnostics,actualepoch60. No thresholds searched or changed. Fixedsafe.8/risk.2. Binwidth.05; descriptive overlap/AUC,not confidence intervals or independent threshold validation.',source_labels_sha256=sha(V76/'results/labels.json'),source_features_sha256=sha(V77/'results/examples.pkl'),source_plan_sha256=sha(V77/'results/plan.json'),checkpoints=checkpoints,code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['run.py','report.py','verify.py']})
 if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==d
 else:save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json')))
 return p
def verify():
 p=v77.verify();d=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(V76/'results/labels.json')==d['source_labels_sha256'] and sha(V77/'results/examples.pkl')==d['source_features_sha256'] and sha(V77/'results/plan.json')==d['source_plan_sha256']
 for f,h in d['code'].items():assert sha(HERE/f)==h
 for r in d['checkpoints']:assert sha(r['path'])==r['sha256']
 return p
def gap_bucket(g):return 'none' if g is None else '0' if g==0 else '1' if g==1 else '2-4' if g<=4 else '5-14' if g<=14 else '15-30' if g<=30 else '31+'
