import bootstrap82 as b
import numpy as np,json,torch
source=b.module('v82_real_pair_data',b.SHARED/'data.py')
def specs():
 p=b.verify();parent=b.c.verify();rr=[];keys={x:set() for x in ['train','validation']}
 for e in parent['full_inputs']:
  seq=e['sequence'];bound=p['train_boundaries'][seq];last=e['info']['validation_frames'];root=b.Path(e['GT']).parents[2];assert b.sha(e['GT'])==e['GT_sha256']
  for phase,first,stop,num in [('train',20,bound,16),('validation',bound+20,last,4)]:
   for j,f in enumerate(np.linspace(first,stop-8,num).astype(int)):
    gap=p['gaps'][j%4];batch,meta=source.load_pair(root,seq,int(f),gap,p['training_resolution']);assert all((ff<=bound)==(phase=='train') for ff in meta['frames']);rr.append(dict(phase=phase,scene=seq,source_frame=int(f),gap=gap,metadata=meta));keys[phase].update((seq,ff) for ff in meta['frames'])
 assert not keys['train']&keys['validation'];b.save(b.OUT/'data_manifest.json',rr);b.save(b.OUT/'data_checks.json',dict(train_pairs=sum(x['phase']=='train' for x in rr),validation_pairs=sum(x['phase']=='validation' for x in rr),train_motion_objects=sum(x['metadata']['motion_pairs'] for x in rr if x['phase']=='train'),validation_motion_objects=sum(x['metadata']['motion_pairs'] for x in rr if x['phase']=='validation'),train_validation_frame_disjoint=True,previous_GT_teacher_forcing=True,current_GT_target_only=True,out_of_range_target_note='Displacement output bounded to±2 box widths/heights; clipped-target count not hidden, measured during training.'))
 return rr

def batch(r):
 p=b.verify();parent=b.c.verify();e=next(e for e in parent['full_inputs'] if e['sequence']==r['scene']);x,meta=source.load_pair(b.Path(e['GT']).parents[2],r['scene'],r['source_frame'],r['gap'],p['training_resolution']);assert meta==r['metadata'];return x
