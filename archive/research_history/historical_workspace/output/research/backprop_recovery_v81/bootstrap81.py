from pathlib import Path
import sys,json,hashlib,csv,importlib.util
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; OUT=HERE/'results'; V77=ROOT/'temporal_overlap_recovery_v77'; V76=ROOT/'continuation_safety_veto_v76'; V73=ROOT/'learned_safe_recovery_v73'
sys.path.insert(0,str(ROOT/'safe_recovery_enrichment_v74'))
import common as c
sys.path.insert(0,str(V73));sys.path.insert(0,str(V77));sys.path.insert(0,str(HERE))
sha=c.sha;save=c.save;write=c.write;module=c.module

def compatible_numpy():
 import numpy.core.numeric as n,numpy.core.multiarray as m
 sys.modules['numpy._core.numeric']=n;sys.modules['numpy._core.multiarray']=m

def freeze():
 p=c.verify()
 plan=dict(name='V81: one safety-aware ranking-loss recovery MLP training experiment',created_UTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),seeds=p['seeds'],train_scenes=p['train_scenes'],train_boundaries=p['train_boundaries'],
 scope='Train a new small recovery MLP with backpropagation. E4 detector, OSNet, V71 scorer/Kalman/lifecycle and proposals frozen. No camera correction, no YOLO fine-tuning, no adaptive fusion/Mahalanobis. Not a jointly trained YOLO feature-map model.',
 data=dict(examples=str(V77/'results/examples.pkl'),examples_sha256=sha(V77/'results/examples.pkl'),labels=str(V76/'results/labels.json'),labels_sha256=sha(V76/'results/labels.json'),total=861,train=592,selection=269,note='Previously used development selection suffixes; no independent test claim. Same examples across3training initializations; data includes paired frozen detector/tracker variants.'),
 features='54=current/past original30 +16past5 observation-history +8overlap/rivalry. No GT/IDs/scene/frame index enters tensor. Standardizer fit labelled training rows only.',
 architecture=dict(inputs=54,hidden=[32,16],activation='ReLU',outputs=['safe_logit','identity_risk_logit'],parameters=2322,output_activation='sigmoid for inference only; BCEWithLogits for training'),
 training=dict(epochs=60,batch=64,optimizer='AdamW',lr=.001,weight_decay=.0001,gradient_clip=5.,ranking_weight=.2,risk_weight=.5,ranking_margin=1.,loss='class-balanced masked safe BCE +0.5 class-balanced masked risk BCE +0.2 mean softplus(1 - (safe-risk)_positive + (safe-risk)_identity_negative). Ranking pairs within batch only; unknown labels ignored.'),
 selection='Fixed safe>=.80 and risk<=.20. Eligible checkpoint accepts >=1 known safe,0 known unsafe,0 known identity-risk on selection examples; minimum validation total objective among eligible; otherwise reject-all fallback. Also save minimum-validation-objective trained diagnostic separately, NOT eligible replacement.',
 inference='Late unmatched-track/unmatched-low-detection recovery only. Fixed V73 GT-free proposal conditions. All candidates get54features; choose highest safe_logit-risk_logit satisfying .80/.20, max1pair/frame. Original V71 matches never overridden; no low-score births. This replaces recovery policy, not the V71 main association model.',
 evaluation='Replay full04/05/11fromframe1, evaluate suffixes only. Compare V71, trained diagnostic, safety-selected policy. Native CLEAR/Identity/HOTA with independent IDTP reconciliation. NO09/13 orV67 evaluation/tuning. Final promotion additionally requires eachseed noIDSWincrease, meanFNlower,FP/Fragnotmore,IDF1/HOTAnotlower.',
 stopping='One architecture, one loss,60epochs x3seeds. No extra threshold/epoch/loss sweep after results. Unsuccessful trained models remain reported as limitations.',
 parent_plan_sha256=sha(c.OUT/'plan.json'),models=p['models'],sources={str(ROOT/f):sha(ROOT/f) for f in ['learned_safe_recovery_v73/tracker.py','learned_safe_recovery_v73/proposals.py','temporal_overlap_recovery_v77/context_features.py']},code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['report81.py','run81.py','verify81.py']})
 if (OUT/'plan.json').exists():return verify()
 save(OUT/'plan.json',plan);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_training=True));return plan

def verify():
 plan=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];c.verify()
 for k in ['examples','labels']:assert sha(plan['data'][k])==plan['data'][k+'_sha256']
 assert sha(c.OUT/'plan.json')==plan['parent_plan_sha256']
 for f,h in plan['sources'].items():assert sha(f)==h
 for f,h in plan['code'].items():assert sha(HERE/f)==h
 return plan
