import common as c
import csv,numpy as np,json
from assignment import iou_matrix
def xyxy(boxes):
 a=np.asarray(boxes,float).copy();a[:,2:]+=a[:,:2];return a
def main():
 p=c.prepare();n=c.module('v61_native',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=n.modules();root=c.V59/'results/tracking/validation_development_half/MOT17/trackers';cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=[f'e04_s{s}' for s in p['seeds']],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={e['sequence']:e['info']['validation_frames'] for e in p['inputs'] if e['seed']==p['seeds'][0]});ds=cls(cfg)
 with (c.V59/'results/tracking/validation_development_half/CLEAR_matches.csv').open() as h:matches=[r for r in csv.DictReader(h) if r['variant'].startswith('e04_s')]
 with (c.V59/'results/tracking/validation_development_half/frame_audit.csv').open() as h:frames={(r['variant'],r['sequence'],int(r['frame'])):r for r in csv.DictReader(h) if r['variant'].startswith('e04_s')}
 hit={}
 for r in matches:hit.setdefault((r['variant'],r['sequence'],int(r['frame'])),set()).add(int(r['gt_id']))
 fnrows=[];checks=[]
 for e in p['inputs']:
  method=f'e04_s{e["seed"]}';scene=e['sequence'];d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');gt_offsets=[0];tr_offsets=[0];masks=[];gboxes=[xyxy(b) for b in d['gt_dets']]
  for f,(ids,boxes,trids) in enumerate(zip(d['original_gt_ids'],gboxes,d['original_tracker_ids']),1):
   native_check=iou_matrix(boxes,xyxy(d['tracker_dets'][f-1]));assert np.allclose(native_check,d['similarity_scores'][f-1],rtol=0,atol=1e-10),'Coordinate IoU differs from native evaluator'
   key=(method,scene,f);miss=np.array([int(i) not in hit.get(key,set()) for i in ids]);assert int(miss.sum())==int(frames[key]['FN']);gt_offsets.append(gt_offsets[-1]+len(ids));tr_offsets.append(tr_offsets[-1]+len(trids));masks.append(miss)
   for gid,box in zip(ids[miss],boxes[miss]):fnrows.append(dict(seed=e['seed'],sequence=scene,frame=f,original_frame=e['info']['first_original_frame']+f-1,gt_id=int(gid),x1=float(box[0]),y1=float(box[1]),x2=float(box[2]),y2=float(box[3])))
  dest=c.OUT/'native'/f's{e["seed"]}'/f'{scene}.npz';dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,gt_ids=np.concatenate(d['original_gt_ids']),gt_boxes=np.concatenate(gboxes),gt_offsets=np.array(gt_offsets),FN_mask=np.concatenate(masks),tracker_ids=np.concatenate(d['original_tracker_ids']),tracker_offsets=np.array(tr_offsets),bbox_format=np.array('xyxy'));checks.append(dict(seed=e['seed'],sequence=scene,GT=int(sum(map(len,d['original_gt_ids']))),FN=int(sum(int(x.sum()) for x in masks)),native_IoU_coordinate_parity_every_frame=True,bbox_format='xyxy',sha256=c.sha(dest)))
 c.write(c.OUT/'FN_reference.csv',fnrows);c.save(c.OUT/'reference_checks.json',checks);assert len(fnrows)==8159;print('REFERENCE FN CASES',len(fnrows),flush=True)
if __name__=='__main__':main()
