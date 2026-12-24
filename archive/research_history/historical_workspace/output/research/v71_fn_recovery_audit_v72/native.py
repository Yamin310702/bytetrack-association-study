from boot import c,OUT,METHOD
import csv,json,numpy as np
from assignment import iou_matrix
def xyxy(a):
 a=np.array(a,float,copy=True);a[:,2:]+=a[:,:2];return a
def main():
 p=c.verify();n=c.module('v72_native_data',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=n.modules();base=c.OUT/'tracking/validation_development_half';names=[f'{METHOD}_s{s}' for s in p['seeds']];cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(base/'MOT17/trackers'),TRACKERS_TO_EVAL=names,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={r['sequence']:r['info']['validation_frames'] for r in p['inputs']});ds=cls(cfg)
 with (base/'CLEAR_matches.csv').open() as h:matches=[r for r in csv.DictReader(h) if r['variant'].startswith(METHOD+'_s')]
 with (base/'frame_audit.csv').open() as h:frames={(r['variant'],r['sequence'],int(r['frame'])):r for r in csv.DictReader(h) if r['variant'].startswith(METHOD+'_s')}
 hits={}
 for r in matches:hits.setdefault((r['variant'],r['sequence'],int(r['frame'])),set()).add(int(r['gt_id']))
 checks=[]
 for e in p['inputs']:
  name=f'{METHOD}_s{e["seed"]}';seq=e['sequence'];d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian');go=[0];to=[0];masks=[];boxes=[xyxy(b) for b in d['gt_dets']]
  for f,(ids,bb,tids) in enumerate(zip(d['original_gt_ids'],boxes,d['original_tracker_ids']),1):
   assert np.allclose(iou_matrix(bb,xyxy(d['tracker_dets'][f-1])),d['similarity_scores'][f-1],atol=1e-10,rtol=0);miss=np.array([int(i) not in hits.get((name,seq,f),set()) for i in ids]);assert int(miss.sum())==int(frames[(name,seq,f)]['FN']);go.append(go[-1]+len(ids));to.append(to[-1]+len(tids));masks.append(miss)
  path=OUT/'native'/f's{e["seed"]}'/f'{seq}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,gt_ids=np.concatenate(d['original_gt_ids']),gt_boxes=np.concatenate(boxes),gt_offsets=go,FN_mask=np.concatenate(masks),tracker_ids=np.concatenate(d['original_tracker_ids']),tracker_offsets=to,bbox_format=np.array('xyxy'));checks.append(dict(seed=e['seed'],sequence=seq,FN=int(sum(x.sum() for x in masks)),frames=e['info']['validation_frames'],native_coordinate_parity=True,sha256=c.sha(path)));print('NATIVE',checks[-1],flush=True)
 c.save(OUT/'native_checks.json',checks)
if __name__=='__main__':main()
