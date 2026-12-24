import boot as b
import numpy as np,pickle,collections
def main():
 p=b.verify();n=b.module('v76_native_select',b.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,mm=n.modules();pool=pickle.load((b.OUT/'pool.pkl').open('rb'));parents=pickle.load((b.c.OUT/'examples.pkl').open('rb'));exclude={b.context_hash(r) for r in parents};targets={};candidates=[]
 for e in p['full_inputs']:
  seq=e['sequence'];end=p['train_boundaries'][seq]
  for seed in p['seeds']:
   for phase,a,bb in [('train',1,end),('selection',end+1,e['info']['validation_frames'])]:
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(b.c.OUT/'evaluation_GT'/phase),TRACKERS_FOLDER=str(b.OUT/'baseline'/phase),TRACKERS_TO_EVAL=[f's{seed}'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:bb-a+1});ds=cls(cfg);d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(f's{seed}',seq),'pedestrian');hits=collections.defaultdict(list)
    def observe(f,t,g,ov,sw):hits[f].append((g,t))
    mm[0].observe_match=observe;mm[0].eval_sequence(d);past={}
    # Previous native IDs may carry legitimate prefix history into selection.
    if phase=='selection':past=dict(targets[(seed,seq,'past_end')])
    for local,f in enumerate(range(a,bb+1),1):
     for r in [r for r in pool if r['seed']==seed and r['sequence']==seq and r['frame']==f]:
      key=b.context_hash(r)
      if key in exclude:continue
      known=r['source_GT'] is not None and r['target_GT'] is not None;prior=past.get(r['target_GT']);conflict=known and (r['source_GT']!=r['target_GT'] or(prior is not None and prior!=r['track_id']));category='ambiguous' if r['ambiguity'] else 'conflict' if conflict else 'clean' if known and r['source_GT']==r['target_GT'] else 'unknown'
      if category=='unknown' and not r['original_chosen']:continue
      candidates.append(dict(**r,context_hash=key,category=category,past_native_target_track=prior))
     for g,t in hits[local]:past[g]=t
    if phase=='train':targets[(seed,seq,'past_end')]=dict(past)
 selected=[]
 for seq in p['train_scenes']:
  for phase in ['train','selection']:
   caps=dict(ambiguous=24 if phase=='train' else 12,conflict=24 if phase=='train' else 12,clean=12 if phase=='train' else 6)
   mandatory=[r for r in candidates if r['sequence']==seq and r['phase']==phase and r['original_chosen']];seen={r['context_hash'] for r in mandatory};selected.extend(mandatory)
   for category,cap in caps.items():
    groups=set();taken=[]
    for r in sorted([r for r in candidates if r['sequence']==seq and r['phase']==phase and r['category']==category and r['context_hash'] not in seen],key=lambda r:r['context_hash']):
     key=(r['target_GT'] if r['target_GT'] is not None else tuple(r['target_plausible']),r['confirmed'],(r['frame']-1)//10)
     if key in groups:continue
     groups.add(key);taken.append(r)
     if len(taken)>=cap:break
    selected.extend(taken);seen.update(r['context_hash'] for r in taken)
 for i,r in enumerate(selected):r['case']=f'n{i:04d}'
 assert len({r['context_hash'] for r in selected})==len(selected)
 with (b.OUT/'extra.pkl').open('wb') as h:pickle.dump(selected,h,protocol=5)
 b.save(b.OUT/'selection_lock.json',dict(sha256=b.sha(b.OUT/'extra.pkl')));b.save(b.OUT/'extra_metadata.json',[{k:v for k,v in r.items() if k!='features'} for r in selected]);b.save(b.OUT/'selection_stats.json',dict(pool=len(pool),eligible=len(candidates),selected=len(selected),by_phase_category={f'{phase}_{cat}':sum(r['phase']==phase and r['category']==cat for r in selected) for phase in ['train','selection'] for cat in ['ambiguous','conflict','clean','unknown']},original_chosen=sum(r['original_chosen'] for r in selected)));print('SELECTED',len(selected),flush=True)
if __name__=='__main__':main()
