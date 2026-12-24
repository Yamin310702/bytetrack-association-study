import boot as b
import numpy as np,pickle,json,collections,argparse
def main(seed):
 p=b.verify();n=b.module('v76_label_native',b.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,mm=n.modules();labels=[];cases=pickle.load((b.OUT/'extra.pkl').open('rb'))
 def evaluate(case,arm):
  seq=case['sequence'];e=next(e for e in p['full_inputs'] if e['sequence']==seq);a,bb=(1,p['train_boundaries'][seq]) if case['phase']=='train' else (p['train_boundaries'][seq]+1,e['info']['validation_frames']);name=case['case']+'_'+arm;cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(b.c.OUT/'evaluation_GT'/case['phase']),TRACKERS_FOLDER=str(b.OUT/'counterfactual'/case['phase']),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:bb-a+1});ds=cls(cfg);d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian');hits=[]
  def observe(f,t,g,ov,sw):hits.append(dict(frame=f+a-1,track=t,GT=g,IDSW=sw))
  mm[0].observe_match=observe;clear=mm[0].eval_sequence(d);ident=mm[2].eval_sequence(d);return dict(FN=int(clear['CLR_FN']),FP=int(clear['CLR_FP']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDF1=100*float(ident['IDF1']),hits=hits,gt_switches=collections.Counter(r['GT'] for r in hits if r['IDSW']))
 for case in [r for r in cases if r['seed']==seed]:
  if case['category'] in ['ambiguous','conflict']:safe=0;risk=1;details=dict(reason='geometric_ambiguity_defer_supervision' if case['category']=='ambiguous' else 'known_identity_or_previous_native_ID_conflict')
  else:
   a=evaluate(case,'accept');d=evaluate(case,'defer');delta={k:a[k]-d[k] for k in ['FN','FP','IDSW','Frag','IDF1']};worse=[g for g,num in a['gt_switches'].items() if num>d['gt_switches'][g]];known=case['category']=='clean';risk=0 if known else -1;wasFN=not any(r['frame']==case['frame'] and r['GT']==case['target_GT'] for r in d['hits']);recovered=any(r['frame']==case['frame'] and r['GT']==case['target_GT'] and r['track']==case['track_id'] for r in a['hits']);full=wasFN and recovered and delta['FN']<0 and not worse and delta['FP']<=0 and delta['Frag']<=0 and delta['IDF1']>=-1e-9;harm=bool(worse) or delta['FP']>0 or delta['Frag']>0 or delta['IDF1']<-1e-9;safe=1 if known and full else 0 if known or harm else -1;details=dict(reason='accept_vs_defer_continuation',current_target_was_FN=wasFN,current_target_recovered=recovered,GTs_more_switches=worse,**{k+'_delta':v for k,v in delta.items()})
  labels.append(dict(case=case['case'],seed=seed,phase=case['phase'],sequence=case['sequence'],frame=case['frame'],safe_label=safe,risk_label=risk,source_GT=case['source_GT'],target_GT=case['target_GT'],category=case['category'],**details))
 b.save(b.OUT/f'extra_labels_s{seed}.json',labels);print('LABELS',seed,len(labels),collections.Counter(r['safe_label'] for r in labels),flush=True);b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
