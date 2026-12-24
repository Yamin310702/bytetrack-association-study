from pathlib import Path
import sys,json,hashlib,pickle
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;V74=ROOT/'safe_recovery_enrichment_v74';V76=ROOT/'continuation_safety_veto_v76';OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(V74))
import common as c
sys.path.insert(0,str(HERE))
save=c.save;write=c.write;sha=c.sha;module=c.module
def read(path):
 import csv
 with path.open() as h:return list(csv.DictReader(h))
def freeze():
 p=c.verify();d=dict(task='Fixed V76 labels/data, add past5 temporal history and current overlap context; no V67/09/13 tuning.',parent_examples_sha256=sha(V76/'results/examples.pkl'),parent_labels_sha256=sha(V76/'results/labels.json'),V76_plan_sha256=sha(V76/'results/plan.json'),V74_plan_sha256=sha(c.OUT/'plan.json'),seeds=p['seeds'],train_scenes=p['train_scenes'],train_boundaries=p['train_boundaries'],comparison_scenes=p['comparison_scenes'],data='Exact861 V76 contexts and labels,592train/269selection. Reconstruct original597 under frozenV71 state and extra264 under frozenV74 state on04/05/11 only. Require all original30features byte-exact. Temporal memory contains last5committed observations, never current/future source observation. Train/selection phases unchanged.',features='Original30 +16temporal +8current-overlap/competition context. All inputs current/past tracker/detection state; no GT/native ID/raw ID/future embeddings. GT labels copied without regeneration.',architectures=dict(temporal=dict(inputs=46,hidden=[32,16],outputs=2,parameters=2066),context=dict(inputs=54,hidden=[32,16],outputs=2,parameters=2322)),training=dict(epochs=60,lr=.001,batch=64,weight_decay=.0001,risk_weight=.5,seeds=p['seeds']),selection='Same V76 rule: at fixed safe>=.80,risk<=.20 accept>=1knownsafe,0knownunsafe/risk; minimum balancedBCE among eligible; explicit reject-all epoch0 otherwise. Independently select each of2architectures from04/05/11suffix only. No09/13/V67 choice. Save min-BCE diagnostic and actualepoch60 weights separately, never substitute them for selected models.',inference='FrozenV74 selects first. New trained veto may reject only that same-state selected pair; no second-candidate promotion. V71/E4/OSNet/KF/lifecycle unchanged. Botharchitectures fully reported; not choose architecture by09/13 outcomes.',evaluation='V71,V74,archivedV76veto,temporal46,context54 across3paired seeds on09/13reuseddevelopment windows; no independent generalization claim. Native combined IDF1/HOTA,not frame-chunk means.',code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['run.py','report.py','verify.py']},frozen_models=[dict(seed=s,base_path=next(r['path'] for r in p['models'] if r['seed']==s),recovery_path=str(c.OUT/'models'/f's{s}'/'best.pt'),recovery_sha256=sha(c.OUT/'models'/f's{s}'/'best.pt'),V76_path=str(V76/'results/models'/f's{s}'/'best.pt'),V76_sha256=sha(V76/'results/models'/f's{s}'/'best.pt')) for s in p['seeds']])
 if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==d
 else:save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_feature_reconstruction_and_training=True))
 return d
def verify():
 p=c.verify();d=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(V76/'results/examples.pkl')==d['parent_examples_sha256'] and sha(V76/'results/labels.json')==d['parent_labels_sha256'];assert sha(c.OUT/'plan.json')==d['V74_plan_sha256'] and sha(V76/'results/plan.json')==d['V76_plan_sha256']
 for f,h in d['code'].items():assert sha(HERE/f)==h
 for r in d['frozen_models']:assert sha(r['recovery_path'])==r['recovery_sha256'] and sha(r['V76_path'])==r['V76_sha256']
 return p
def numpy_compat():
 import numpy.core.numeric as nn,numpy.core.multiarray as nm
 sys.modules['numpy._core.numeric']=nn;sys.modules['numpy._core.multiarray']=nm
