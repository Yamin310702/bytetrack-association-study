from pathlib import Path
import sys,json,types
H=Path(__file__).resolve().parent;OUT=H/'results';ROOT=H.parent
sys.path.insert(0,str(ROOT/'appearance_memory_v84'));import bootstrap84 as c
save=c.save;write=c.write;sha=c.sha;module=c.module
def freeze():
 p=c.verify();plan=dict(task='First-handoff audit then single-factor low-score recovery eligibility 4→16',before_gap_replay=True,methods=['V82','gap16'],max_low_gaps={'V82':4,'gap16':16},detector_motion_checkpoint=p['checkpoint'],checkpoint_sha256=p['checkpoint_sha256'],V84_plan_sha256=sha(c.OUT/'plan.json'),data=p['inputs'],boundaries=p['boundaries'],changed='Only config.low_recovery_gap,4→16. Chosen posthoc to cover observed9–15 gaps. This is reused development evaluation, not held-out tuning/validation.',fixed='V82 same YOLO/OSNet/V71 learned reward, original highIoU.30/lowIoU.50, highscore.60/lowscore.10, TTL=fps, no new low births, Hungarian, motionalpha.25 only missinggap1..4. No V84 learned-memory intervention. No GT online.',inference='Fresh shared P3 per frame, actual motion corrections per arm using its OWN causal history. Cached same detection boxes/OSNet; exact freshdecode assertion. Do NOT reuse V82 displacement logs for changed histories.',cohort='Same102GTvisibility episodes; V82 anchored83 / safe48 / failed35. Pairwise common-anchor, all-GT categories, oldID handoff and full-scene native IDSW/IDF1/HOTA/FN/FP/Frag.',selection='After full development evaluation, freeze gap16 only if IDSW/FP/FN/Frag notmore,IDF1/HOTA notless, pairedsafe notless and no newhandoff episodes. Otherwise retain4; no more settings. If no improvement, do not claim improved model.',external='Inventory first unused public-train DanceTrack ID by metadata/actual usage, not image content. If new sequence is obtained, lock selectedgap before accessing its frames/GT; compare two preregistered settings once without tuning. Existing09/13,V67/all25Danceval are exposed and not independent.',code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common85.py','infer85.py','evaluate85.py','recover85.py']})
 if (OUT/'plan.json').exists():return verify()
 save(OUT/'plan.json',plan);save(OUT/'freeze_lock.json',dict(plan_sha256=sha(OUT/'plan.json'),before_gap_inference=True));return plan
def verify():
 c.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['plan_sha256'];assert sha(c.OUT/'plan.json')==p['V84_plan_sha256']
 for n,h in p['code'].items():assert sha(H/n)==h
 return p
def evaluation_context():
 verify();return types.SimpleNamespace(OUT=OUT,ROOT=ROOT,b=c.b,verify=lambda:(verify(),c.verify())[1],save=save,write=write)
