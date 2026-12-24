from pathlib import Path
import sys,json,datetime,gzip,pickle
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'expanded_handoffs_v100'));import common100 as a
V95=a.V95;V96=a.V96;SEEDS=a.SEEDS;save=a.save;write=a.write;sha=a.sha;module=a.module

def frames(phase,seq):
 path=a.OUT/'mining_traces'/f'{seq}.pkl.gz' if phase=='oof' else ROOT/'box_retention_v101/results/traces'/f'{seq}.pkl.gz'
 with gzip.open(path,'rb') as f:
  index=0
  while True:
   try:r=pickle.load(f)
   except EOFError:break
   index+=1;assert r['frame']==index
   if phase=='oof':yield r['baseline_frame'],r['baseline_high']
   else:
    b=r['methods']['base'];fr=dict(frame=index,pre=b['pre'],outputs=b['outputs'],events=b['events']);high=next((s for s in b['stages'] if s['stage']=='high'),None);yield fr,None if high is None else dict(ids=high['ids'],predictions=high['predictions'])

def cache(phase,seq):
 return next(r['path'] for r in V95.verify()['cache'] if r['scene']==seq) if phase=='oof' else str(V96.OUT/'cache'/f'{seq}.npz')

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=a.verify();v=V96.verify();spec=json.loads((V95.OUT/'train_plan.json').read_text());traces=[dict(path=str(a.OUT/'mining_traces'/f'{s}.pkl.gz'),sha256=sha(a.OUT/'mining_traces'/f'{s}.pkl.gz')) for s in p['scenes']]+[dict(path=str(ROOT/'box_retention_v101/results/traces'/f'{s}.pkl.gz'),sha256=sha(ROOT/'box_retention_v101/results/traces'/f'{s}.pkl.gz')) for s in v['selected']];d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),seeds=SEEDS,scenes=p['scenes'],train_end=p['train_end'],training_GT_root=p['training_GT_root'],selected=v['selected'],excluded=v['excluded'],parent_plan_sha256=sha(a.OUT/'data_plan.json'),V95_examples_sha256=sha(V95.OUT/'examples.pkl'),V95_model_and_bias=v['models'],traces=traces,cache=[dict(phase=phase,scene=s,path=cache(phase,s),sha256=sha(cache(phase,s))) for phase,ss in [('oof',p['scenes']),('external',v['selected'])] for s in ss],training=dict(epochs=60,lr=.003,wd=.0001,clip=5,seeds=SEEDS,bias_grid=spec['bias_grid'],architecture='EXACT original V95 model95.py/features26/query12,562params. Same balancedqueryCE+.25groupbalancedBCE,hardweight2,fullbatchAdamW;only training coverage changes. Initialize same seeds from scratch for controlled data-only comparison;not residual/motion training.',epoch='Mean heldscene new-head loss,then fullrefit. Normalize fit scenes only. OOF new head only;oldwholepipeline has previoustrainingexposure.'),collection='Full MOT17-04/05/11 promoted to training:1050+837+900=2787frames. Former validationtails are TRAIN,not independent validation. Same exact original V95 conservative labels and natural first-confirmation queries;targettwohigh+source2high+no known contradictory source observations+latest nativeGTID strictly BEFORE birth. Sameperson wrongpriorID is NEGATIVE even when appearance agrees. Structurallyforbidden actions negative,notclaims differentpeople. Unknownsmasked. No synthetic swaps/labels,externalGT not used.',scope='V95 output-ID-only retraining. All V82raw boxes/scores/order/states/motion/detector/OSNet unchanged. Causal cached trace replay reproduces originalV95 byteexact. Same globalone-to-oneDecoder/collisionguard;no aliaschains/no provisionalID/no box deletion.',selection='Only fulltraining OOF native metrics vs same-seed frozenV95 reference: every sceneFN<=V95,IDSW<=V95,IDF1>=V95 and strictly fewercombinedIDSW. PicklowestIDSW,highestIDF1,lowestFN,higherbias ties among0/1/2/4. ElseOFFreuseoldV95. Lockmodels/selectionbeforeexternal. Also report fixedrawbias0 all3seeds without usingexternal tochoose.',evaluation='Allseeds onalready-auditedDanceTrack0023/24/27,2649frames. Developmentcomparison,notnewindependenttest. No0016/0020imagesGTaccess. No newthreshold/epoch/seedselectionafteroutcome. Nativefullsequence metrics,notmeanofchunks.',dependencies={str(f):sha(f) for f in [V95.H/'model95.py',V95.H/'train95.py',ROOT/'frozen_validation_v96/features96.py',ROOT/'frozen_validation_v96/decoder96.py']},sources={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common103.py','collect103.py','train103.py','infer103.py','select103.py']});save(OUT/'plan.json',d);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 a.verify();v=V96.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(a.OUT/'data_plan.json')==p['parent_plan_sha256'];assert sha(V95.OUT/'examples.pkl')==p['V95_examples_sha256'];assert not set(p['selected'])&set(p['excluded'])
 for f,h in p['dependencies'].items():assert sha(f)==h
 for f,h in p['sources'].items():assert sha(H/f)==h
 for r in p['traces']+p['cache']:assert sha(r['path'])==r['sha256']
 return p
