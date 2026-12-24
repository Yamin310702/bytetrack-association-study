from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;OUT=H/'results'
sys.path.insert(0,str(H.parent/'v95_switch_audit_v98'))
import common98 as previous
save=previous.save;write=previous.write;sha=previous.sha
METHODS=['V95_control','GT_gate_only','GT_forced_live']
def freeze():
 if (OUT/'plan.json').exists():return verify()
 previous.verify();v=previous.parent.parent;vp=v.verify()
 cases=[r for r in json.loads((previous.OUT/'static_cases.json').read_text()) if r['seed']==20261203]
 assert len(cases)==136 and len({(r['sequence'],r['GT'],r['frame']) for r in cases})==136
 p=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=vp['selected'],excluded=vp['excluded'],primary_seed=20261203,methods=METHODS,target_event_count=136,
 scope='Offline GT-assisted diagnostic on REUSED DanceTrack0023/0024/0027. Not independent validation, not a deployable model, not a mathematically optimal global ceiling. No training or fitting. Never inspect0016/0020.',
 intervention='At the136 fixed baseline event keys only, GT-to-cached-detection one-to-one IoU>=0.5 provides current detection. Each trajectory uses its OWN past CLEAR matches to choose the last raw source of that GT. Gate arm expands an edge only if both source and detection already belong to the same stage; recompute features and original scorer. Forced-live arm reserves GT pair before ordinary stages, even if another active track would take it. Original TTL, confirmation, boxes, weights, thresholds remain unchanged; expired tracks are NOT resurrected; no invented boxes or GT output relabels.',
 motion='Fresh shared frozen YOLO P3 per frame, cached detections checked bit-exact; all3 causal arms independently recompute motion corrections from their own tracker histories. Separate V95 alias decoders and EMA memory. No reuse of baseline motion for changed histories.',
 source='Incremental native CLEAR-equivalent matching at IoU0.5 using current outputs and past associations only. Public ID is used for CLEAR continuity; raw output ID locates internal source. Baseline matcher must reproduce every archived native match/IDSW exactly. Current GT detection matching has no future frames.',
 stop_rule='Proceed beyond step1 only if BOTH >13 of136 target switches disappear AND net whole-sequence IDSW reduction>13 (strictly more than10% of136). Count unmatched target frames separately, not as recovered identity. Report collateral/new switches, FN, FP, IDF1,HOTA and per-scene regressions. A successful oracle only establishes possible headroom; does not prove a GT-free method works.',
 seed_scope='Single predeclared primary seed20261203, not a best-seed selection and not cross-seed evidence.',
 parent_plan_sha256=sha(previous.OUT/'plan.json'),events_sha256=sha(previous.OUT/'static_cases.json'),cases=cases,
 dependencies={str(v.OUT/'cache'/f'{s}.npz'):sha(v.OUT/'cache'/f'{s}.npz') for s in vp['selected']},
 code={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_oracle_outcomes=True));return p
def verify():
 previous.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256']
 assert sha(previous.OUT/'static_cases.json')==p['events_sha256']
 for f,h in p['code'].items():assert sha(H/f)==h,(f,'code changed')
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p
