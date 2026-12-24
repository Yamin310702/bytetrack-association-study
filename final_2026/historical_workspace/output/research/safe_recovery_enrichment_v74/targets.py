import common as c
import numpy as np,json,collections
def main():
 p=c.verify();n=c.module('v74_train_targets',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,mm=n.modules();out={}
 for seed in p['seeds']:
  for seq in p['train_scenes']:
   name=f'baseline_s{seed}';cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.OUT/'evaluation_GT/train'),TRACKERS_FOLDER=str(c.OUT/'label_tracking/train/MOT17/trackers'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:p['train_boundaries'][seq]});ds=cls(cfg);d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian');hits=collections.defaultdict(list)
   def observe(f,t,g,ov,sw):hits[f].append((g,t))
   mm[0].observe_match=observe;mm[0].eval_sequence(d);history={}
   for f,ids in enumerate(d['original_gt_ids'],1):
    found={g for g,t in hits[f]};missing=[int(g) for g in ids if int(g) not in found];out[f'{seed}|{seq}|{f}']=dict(FN=missing,previous={str(g):history.get(g) for g in missing})
    for g,t in hits[f]:history[g]=t
 c.save(c.OUT/'training_native_targets.json',out);print('TRAINING PREFIX TARGETS',len(out),flush=True)
if __name__=='__main__':main()
