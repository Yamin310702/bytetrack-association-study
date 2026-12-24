from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'official_frozen_comparison_v97'));import common97 as parent
save=parent.save;write=parent.write;sha=parent.sha;module=parent.module

def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=q['selected'],excluded=q['excluded'],parent_plan_sha256=sha(parent.OUT/'plan.json'),native_matches_sha256=sha(parent.OUT/'tracking/external/CLEAR_matches.csv'),scope='Read-only descriptive audit of already evaluated V96/V97 scenes. No tuning/training/threshold/seed selection on these scenes; no0016/0020 content. Exact event keys rather than raw identity numbers; official unmatched events separated from genuine stable tracking.',replay='Frozen fresh V82 P3 forward, detections exact-checked against V96 cache, OSNet cached descriptors reused; passive hooks log stage decisions and confirmation without changing decisions. All V82/V95 outputs and action/collision logs must exactly reproduce V96. Never use GT during replay. This is a diagnostic replay, not a new independent evaluation.',analysis='GT offline only. Distinguish inherited V82 switch, V95 relink/collision artifact, first/new track, source handoff, mixed/unknown observations, lost eligibility, IoU gate, reward rejection and assignment competition. Unknown ownership stays unknown. Stage blocks are proximal observations not proof of root cause. Any GT-assisted ceilings or intervention examples are diagnostic only, not deployable performance.',next='Prefer training-only hard-negative/rivalry and prior-ID-preservation data for any learned change. A safe reduction with FN<=V95 and IDF1>=V95 is an empirical requirement, not guaranteed. Do not suppress outputs to lower IDSW.',code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common98.py','trace98.py']});save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 parent.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(parent.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(parent.OUT/'tracking/external/CLEAR_matches.csv')==p['native_matches_sha256']
 for f,h in p['code'].items():assert sha(H/f)==h
 return p
