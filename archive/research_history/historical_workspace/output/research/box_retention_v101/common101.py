from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'expanded_handoffs_v100'));import common100 as a
V95=a.V95;V96=a.V96;save=a.save;write=a.write;sha=a.sha;module=a.module;SEEDS=a.SEEDS

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=a.verify();models=json.loads((a.OUT/'models_lock.json').read_text());files=[]
 for phase in ['oof','external']:
  f=json.loads((a.OUT/f'{phase}_complete.json').read_text())
  for r in f['predictions']:
   if '/V95_s' in r['path'] or '/raw_s' in r['path']:files.append(r)
 deps=[ROOT/'appearance_memory_v84/tracker84.py',a.H/'model99.py',a.H/'features99.py',ROOT/'frozen_validation_v96/decoder96.py',ROOT/'frozen_validation_v96/features96.py'];d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_plan_sha256=sha(a.OUT/'data_plan.json'),model_lock_sha256=sha(a.OUT/'models_lock.json'),models=models['models'],parent_predictions=files,seeds=SEEDS,train_scenes=p['scenes'],train_end=p['train_end'],selected=a.a.verify()['selected'],excluded=p['excluded'],training_GT_root=p['training_GT_root'],checkpoint=p['checkpoint'],rank_checkpoint=p['rank_checkpoint'],v95_models=p['v95_models'],scope='Frozen V100 FN rejection audit plus GT-free output box retention. No retraining or score/gate/TTL changes. Training-only choice of two fixed output-ID rules. Already audited DanceTrack0023/24/27 are development comparison,not independent test. Never0016/0020.',audit='Extra misses are exact GT-frame V95matched/V100unmatched keys,not net FN. Report gains separately. Cached useful box IoU>=0.5; distinguish no emitted useful box from native assignment competition. Passive causal V100trace must reproduce all outputs before offline GT stage analysis.',rules='Both retain EXACT V95box/score/order envelope every frame,including baselineFP; not GT-selected rescue. Original rawV82ID used ONLY as past box-chain bookkeeping,never copied as rejected output identity. If V100emits same detection,keep its neural outputID (with persistent alias mapping); if missing,allocate fresh provisionalID>=1000000 across consecutive omitted frames of same box chain. No old acceptedID reused on rejection. keep_new never bridges. keep_bridge bridges a provisionalstreak to first-seen unclaimed neuralID only when same box chain was provisional at previousframe; consume bridge once. NeuralIDs seen anywhere in previous raw outputs cannot be hijacked. No future maxima or GT. NN-only extra boxes excluded in this fixed-envelope identity ablation; disclose lost gains.',selection='Perseed choose keep_new/keep_bridge only if each training scene FN<=V95,IDSW<=V95,IDF1>=V95 and combinedIDSW strictlylower. Among eligible minimize combinedIDSW,then maximizeIDF1,then minimizeFN,then preferkeep_new. ElseV95fallback. Lock before external candidate outputs/native metrics. Report both raw candidates and allseeds regardless selection.',geometry_caveat='Identical boxes do not guarantee identical native CLEAR FN under ID-dependent matching; measure it. Provisional IDs and bridges do not prove same-person recovery.',source_hashes={str(f):sha(f) for f in deps},code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common101.py','policy101.py','candidates101.py','trace101.py','evaluate101.py','select101.py']});save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 a.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(a.OUT/'data_plan.json')==p['parent_plan_sha256'];assert sha(a.OUT/'models_lock.json')==p['model_lock_sha256']
 for r in p['parent_predictions']:assert sha(r['path'])==r['sha256']
 for f,h in p['source_hashes'].items():assert sha(f)==h
 for f,h in p['code'].items():assert sha(H/f)==h
 return p

def arrays(phase,seq,seed):
 import numpy as np
 parent=a.OUT/'tracking'/phase/'MOT17/trackers';base=np.loadtxt(parent/f'V95_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);raw=np.loadtxt(parent/f'raw_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);bp=a.OUT/'tracking/mining/MOT17/trackers/V82/data'/f'{seq}.txt' if phase=='oof' else V96.OUT/'tracking/external/MOT17/trackers/V82/data'/f'{seq}.txt';box=np.loadtxt(bp,delimiter=',',ndmin=2);assert base.shape==box.shape and np.array_equal(base[:,[0,2,3,4,5,6,7,8,9]],box[:,[0,2,3,4,5,6,7,8,9]]);return base,raw,box

def detkey(row):
 import numpy as np
 return np.array([row[2],row[3],row[2]+row[4],row[3]+row[5],row[6]],np.float32).tobytes()
