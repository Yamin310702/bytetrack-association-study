"""Training-only V95 warm-start long-gap experiment; immutable declared protocol."""
from pathlib import Path
import sys,json,datetime,gzip,pickle
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'trainable_diverse_memory_v115'));import common115 as data
sys.path.insert(0,str(ROOT/'age_relink_v125'));import common125 as reference
save=data.save;sha=data.sha;write=data.write
def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=data.verify();r=reference.verify()
 plan=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),inputs=p['inputs'],GT=p['GT'],models=p['models'],seeds=p['seeds'],biases=p['biases'],primary_seed=p['primary_seed'],train_end=r['train_end'],scenes=r['scenes'],excluded=r['excluded'],training_frames=8424,selection_frames=974,
  scope='Ten registered TRAIN videos only. Whole-video held-out new-head folds04/05/11, evaluate only their original974prefix frames. Upstream models have prior exposure: repeated development, NOT independent whole-pipeline validation. No excluded/protected video inference, images, GT or tuning.',
  changes='Only warm-start original562parameterV95candidate/no-match MLP. Frozen original normalization,detector,OSNet,V82rawmotion,EMA. Compare stock1s teacher,2s retention-only teacher,exact2s copied-init control,30epoch trained2s head. Passive2s archive only; no predicted outputs or raw-lifecycle changes.',
  collection='Causal KF states reconstructed from frozen raw births/observations. Validate frozen high-stage predictions outside neural short gaps and V125prefixstock/2s query tensors exactly. GT only after features/raw outputs are hash-locked. Unique-owner labels plus native rawV82prior-ID; unknown masked. Stock and expanded views are paired views,not independent new events.',
  optimizer=dict(epochs=30,lr=.0003,weight_decay=.0001,clip=5,optimizer='AdamW',batch='full batch paired natural query views',normalization='frozen original checkpoint buffers'),
  loss='0.5 stock balanced queryCE+.25pairBCE +0.5 extended same +0.5 class-balanced eligible known long-gap relative BCE +0.5 verified-teacher-action/no-match margin0.25 preservation hinge +0.05 teacher-relative anchor MSE. QueryCE/long BCE include fixed seed bias. Unknown not negative. Teacher positives are actual stock decoder actions verified GTcorrect; teacher no-match only complete known-negative queries whose maximum eligible advantage<=0.',
  validation='Entire held video excluded from fitting incl later frames; mean held-prefix objective .5stock+.5expanded+.5long; perseed choose minimum mean3fold epoch, plus predeclared epochs10/20/30. No bias/TTL/loss/epoch extension after outcomes.',
  selection='ONE checkpoint rule must pass every scene AND combined for ALL3seeds: FN<=same-seed stockV95, IDSW<=, IDF1>= (1e-9 tolerance), primaryseed3strictcombinedIDSWlower. Report FP/HOTA/Frag/all regressions. Tie lowerprimaryIDSW,largestworstIDF1delta,earlierfixedepoch beforebest_loss. Else retainV95; no full refit/deployment of failed candidates.',
  parent_data_sha256=sha(data.OUT/'plan.json'),reference_sha256=sha(reference.OUT/'plan.json'),codes={f.name:sha(f) for f in H.glob('*.py')})
 assert not {i['scene'] for i in plan['inputs']}&set(plan['excluded'])
 save(OUT/'plan.json',plan);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_collection_and_training=True));return plan
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'code changed after freeze')
 return p
def records(seq):
 with gzip.open(OUT/'replay'/f'{seq}.pkl.gz','rb') as h:
  while True:
   try:yield pickle.load(h)
   except EOFError:return
def put(phase,method,seq,rows):
 import csv
 f=OUT/'tracking'/phase/'MOT17/trackers'/method/'data'/f'{seq}.txt';f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('w',newline='') as h:csv.writer(h).writerows(rows)
 save(f.with_suffix('.json'),dict(prediction_sha256=sha(f),GT_runtime=False,raw_box_set_preserved=True))
 return dict(path=str(f),sha256=sha(f))
if __name__=='__main__':print(json.dumps(freeze(),indent=2))
