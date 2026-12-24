"""Check pre/post clipping duplicate geometry with the same frozen detector."""
from pathlib import Path
import sys,json,csv
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'assignment_rivalry_v20/results'
sys.path.insert(0,str(HERE.parent/'association_training_v18'));import assoc_config as q
import infer_res as io
import torch,numpy as np
from assignment import iou_matrix
from ultralytics.utils.nms import non_max_suppression

def main():
    plan=json.loads((OUT/'plan.json').read_text());rows=list(csv.DictReader((OUT/'birth_origins.csv').open()));selected=[r for r in rows if r['old_output_vs_birth_detection_IoU'] and float(r['old_output_vs_birth_detection_IoU'])>.7];torch.set_num_threads(1);io.cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);model,_=q.source.load(Path(plan['checkpoint']));model.eval().requires_grad_(False);result=[]
    for r in selected:
        scene=r['scene'];frame=int(r['birth_frame']);snap=next(s for s in json.loads((OUT/scene/'inspection.json').read_text()) if s['frame']==frame);old_event=next(e for e in snap['events'] if e['track_id']==int(r['older_track']));k=int(r['birth_det_index']);j=old_event['det_index'];image,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{frame:06d}.jpg',640)
        with torch.no_grad():
            raw=model.detector(image);pred=raw[0] if isinstance(raw,(list,tuple)) else raw;det=non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0];unclipped=det[:,:5].cpu().numpy().copy();unclipped[:,[0,2]]=(unclipped[:,[0,2]]-tr['left'])/tr['sx'];unclipped[:,[1,3]]=(unclipped[:,[1,3]]-tr['top'])/tr['sy'];clipped=unclipped.copy();clipped[:,[0,2]]=np.clip(clipped[:,[0,2]],0,tr['width']);clipped[:,[1,3]]=np.clip(clipped[:,[1,3]],0,tr['height']);valid=(clipped[:,2:4]>clipped[:,:2]).all(1);clipped=clipped[valid];unclipped=unclipped[valid];cached=np.array(snap['boxes'],np.float32);assert clipped.shape==cached.shape and clipped.tobytes()==cached.tobytes()
        pre=float(iou_matrix(unclipped[[k],:4],unclipped[[j],:4])[0,0]);post=float(iou_matrix(clipped[[k],:4],clipped[[j],:4])[0,0]);assert pre<=.7+1e-6 and post>.7
        result.append(dict(scene=scene,frame=frame,older_track=int(r['older_track']),newer_track=int(r['newer_track']),birth_det_index=k,older_matched_det_index=j,unclipped_IoU=pre,clipped_IoU=post,same_raw_NMS_threshold=.7,exact_clipped_detections_match_cache=True))
    with (OUT/'boundary_clipping.csv').open('w',newline='') as f:
        if result:w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    q.save(OUT/'boundary_cases.json',result)
    q.save(OUT/'boundary_checks.json',dict(frames=len(result),all_preclip_IoU_le_point7=True,all_postclip_IoU_gt_point7=True,all_fresh_detections_match_cached=True,checkpoint_unchanged=q.digest(Path(plan['checkpoint']))==plan['checkpoint_sha256']));print(result,flush=True)
if __name__=='__main__':main()
