import common102 as c
import json,csv,pickle,collections,numpy as np
p=c.verify();rows=pickle.load((c.OUT/'examples.pkl').open('rb'))['rows'];native=collections.defaultdict(set)
for r in csv.DictReader((c.a.OUT/'tracking/mining/CLEAR_matches.csv').open()):
 if r['variant']=='V82':native[r['sequence'],int(r['frame'])].add(int(r['gt_id']))
free=[]
for r in rows:
 for j,k in enumerate(r['det_indices']):
  if r['free'][j] and r['labels'][j]>=0:
   free.append(dict(scene=r['scene'],frame=r['frame'],source=r['source'],GT=r['source_GT'],det=k,label=int(r['labels'][j]),stage=r['stage'],teacher_reward=float(r['teacher'][j]),GT_already_matched_by_baseline=r['source_GT'] in native[r['scene'],r['frame']]))
c.write(c.OUT/'free_training_examples.csv',free);out=[]
for seed in c.SEEDS:
 model=next(m for m in json.loads((c.OUT/'models_lock.json').read_text())['models'] if m['seed']==seed);scores=list(csv.DictReader((c.OUT/'OOF_scores'/f's{seed}.csv').open()));accepted=[r for r in scores if r['free']=='True' and float(r['p_same'])>=model['cutoff']];a=[]
 for r in accepted:
  rr=next(z for z in free if (z['scene'],z['frame'],z['source'],z['det'])==(r['scene'],int(r['frame']),int(r['source']),int(r['det'])));a.append(dict(**rr,p_same=float(r['p_same'])))
 out.append(dict(seed=seed,accepted=a,known_wrong_free_calibration_count=model['calibration_known_free_negatives'],threshold=model['cutoff']))
c.save(c.OUT/'training_diagnostics.json',dict(free_examples=free,models=out,note='Pair correctness is not equal to new GT coverage; two conservative known free negatives cannot establish deployment safety. Closed-loop native metrics decide.'))
print(json.dumps(out,indent=2))
