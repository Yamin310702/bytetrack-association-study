from pathlib import Path
import sys,json,pickle,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PARENT=ROOT/'safe_recovery_enrichment_v74'
sys.path.insert(0,str(PARENT))
import common as c
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
save=c.save;write=c.write;sha=c.sha;module=c.module
def read(path):
 import csv
 with path.open() as h:return list(csv.DictReader(h))
def freeze():
 p=c.verify();d=dict(parent_plan_sha256=sha(c.OUT/'plan.json'),parent_examples_sha256=sha(c.OUT/'examples.pkl'),parent_labels={str(s):sha(c.OUT/f'labels_s{s}.json') for s in p['seeds']},recovery_models=[dict(seed=s,path=str(c.OUT/'models'/f's{s}'/'best.pt'),sha256=sha(c.OUT/'models'/f's{s}'/'best.pt')) for s in p['seeds']],seeds=p['seeds'],train_scenes=p['train_scenes'],train_boundaries=p['train_boundaries'],comparison_scenes=p['comparison_scenes'],task='One frozen-protocol continuation-safety veto experiment after V75; no09/13orV67 tuning.',collection='Frozen V74 policy trajectories on04/05/11 only. Original597 examples preserved. Extra deterministic per(scene,phase,category,GT,10-frame-block) sampling: train ambiguous24/conflict24/clean12 per scene; selection ambiguous12/conflict12/clean6 per scene. Include all original V74 accepted actions on those scenes. No09/13/V67 data collection. Exact duplicate contexts excluded. Temporal phases maintained.',labels='Offline ambiguity risk means multiple plausible valid GT people in source/target crop, not proven wrong identity. Such cases safe0/risk1. Known source-target mismatch or previous native target-ID conflict safe0/risk1. Clean compatible same-person candidates: force versus defer this action, then continue frozen V74 within phase only. Safe1 iff recovered nativeFN, lowerFN, no GTmoreIDSW, nonhigherFP/Frag, nonlowerIDF1. Otherwise safe0 when proven no full benefit, unknowns masked. No future outcomes across train boundary.',architecture='Same30→32ReLU→16ReLU→2logits,1554parameters. Train fresh safety veto; no change to YOLO/OSNet/KF/V71 or original V74 proposal/ranking. V74 first selects one action, then veto MLP can only reject it.',training=dict(epochs=60,lr=.001,batch=64,risk_loss_weight=.5,weight_decay=.0001),selection='Original180 validation examples plus predetermined04/05/11 on-policy suffix examples. At fixed safe>=.80,risk<=.20, new classifier must accept>=1knownsafe and0knownunsafe/risk. Choose minimum balancedBCE objective among eligible; reject-all epoch0 if none. Additionally report intersection with frozen V74. No09/13/V67 metric selection.',inference='Original V74 choose first. Apply only if veto safe>=.80 AND veto risk<=.20. No reassignment to second candidate. This can remove V74 actions, not expand its initial candidate set. Full closed-loop trajectories may still differ after veto.',evaluation='All3 paired detector/base seeds: V71 vs unchangedV74 vs learnedveto;09/13 are reused development windows, not independent evaluation. Report allseeds, FP/FN/IDSW/Frag/IDF1/HOTA; no frame chunk mean. One preregistered training run, no threshold sweeps or outcome-based checkpoint choice.',code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['run.py','report.py','verify.py']})
 if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==d
 else:save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_collection_training=True))
 return d
def verify():
 p=c.verify();d=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256']
 for f,h in d['code'].items():assert sha(HERE/f)==h
 assert sha(c.OUT/'examples.pkl')==d['parent_examples_sha256']
 for s,h in d['parent_labels'].items():assert sha(c.OUT/f'labels_s{s}.json')==h
 for r in d['recovery_models']:assert sha(r['path'])==r['sha256']
 assert sha(c.OUT/'plan.json')==d['parent_plan_sha256'];return p
def context_hash(r):return hashlib.sha256(f"{r['seed']}|{r['sequence']}|{r['frame']}|".encode()+r['features'].tobytes()).hexdigest()
