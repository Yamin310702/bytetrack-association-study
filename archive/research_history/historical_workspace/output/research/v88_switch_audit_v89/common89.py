from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'joint_memory_motion_identity_v88'));import common88 as a
save=a.save;write=a.write;sha=a.sha;module=a.module
def freeze():
 p=a.verify();d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objective='Explain V88 vs V82 IDSW by archive-exact instrumented replay, same-state interventions and motion-only rollouts. Diagnostic only, no training/tuning.',V88_plan_sha256=sha(a.OUT/'plan.json'),excluded=['dancetrack0016','dancetrack0020'],scenes=p['scenes'],seeds=p['seeds'],boundaries=p['boundaries'],inputs=p['inputs'],checkpoints={f'joint_s{s}':dict(path=str(a.OUT/'models/joint'/f's{s}/best.pt'),sha256=sha(a.OUT/'models/joint'/f's{s}/best.pt')) for s in p['seeds']},arms=['V82']+[f'{mode}_s{s}' for s in p['seeds'] for mode in ['joint','motion_only']],protocol='Same V88 frozen detector/OSNet/ranker, gates,gap4,lifecycle,writes. All original V82/3joint archives must reproduce exactly. 3motion-only controls use corresponding selected trainedmotion with residual identity head off. Full suffix metrics allseeds. IDSW events compared by(scene,GT,frame), not raw cross-arm track numbers; report joint-only/shared/V82-only and timing-nearby events. Every event traced to previous CLEAR ID and selected stage. Detailed old/new-track contexts cover previous CLEAR match through switch and previous two frames; full source history and memory provenance logged. Same-state head-off/Hungarian counterfactuals, baseline-motion-branch counterfactual, and targeted memory slot removal are diagnostic interventions, not deployable GT rules or tuned settings.',no_external_test=True,no_training=True,no_threshold_selection=True,code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common89.py','prepare89.py','trace89.py','evaluate89.py','recover89.py']})
 if (OUT/'plan.json').exists():return verify()
 save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_replay=True));return d
def verify():
 p=json.loads((OUT/'plan.json').read_text());a.verify();assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(a.OUT/'plan.json')==p['V88_plan_sha256']
 for r in p['checkpoints'].values():assert sha(r['path'])==r['sha256']
 for n,h in p['code'].items():assert sha(H/n)==h
 assert all('dancetrack' not in x['path'].lower() for x in p['inputs']);return p
