"""Color features from detector crops; reuse exactly the 517 conservative labels."""
import csv,json
from pathlib import Path
from collections import defaultdict,deque
import cv2
import numpy as np
import appearance_runtime as a
n=a.n;c=a.c;HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
def load_features(scene):
    with np.load(c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
    with np.load(OUT/'features'/(scene+'.npz')) as f:features=f['features']
    return boxes,offsets,features

def main():
    cv2.setNumThreads(2);OUT.mkdir(exist_ok=True);(OUT/'features').mkdir(exist_ok=True);split=json.loads((c.ARCHIVE/'split_info.json').read_text());metadata=list(csv.DictReader((ROOT/'neural_recovery_study/results/pair_label_audit.csv').open()));bykey=defaultdict(deque)
    for q in metadata:bykey[q['sequence'],int(q['frame']),int(q['track_id']),float(q['IoU']),float(q['score'])].append(q)
    bases=[];histories=[];lengths=[];labels=[];scenes=[];checks={};invent=[]
    for scene,info in split.items():
        cache=c.OUT/'inputs/mot_ablation_pipeline/cache'/(scene+'.npz')
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        feats=[];frame_hashes=[]
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            original=info['first_original_frame']+frame-1;imagefile=Path.home()/'Downloads/MOT17/train'/scene/'img1'/f'{original:06d}.jpg';image=cv2.imread(str(imagefile));assert image is not None,imagefile
            frame_hashes.append(dict(frame=frame,original_frame=original,sha256=c.m.study.sha256(imagefile)))
            feats.extend(a.hsv.descriptor(image,d[:4]) for d in boxes[start:end])
        features=np.stack(feats);np.savez_compressed(OUT/'features'/(scene+'.npz'),features=features)
        c.m.study.save_json(OUT/'features'/(scene+'.json'),dict(detection_cache_sha256=c.m.study.sha256(cache),feature_sha256=c.m.study.sha256(OUT/'features'/(scene+'.npz')),descriptor_source_sha256=c.m.study.sha256(ROOT/'appearance_study/appearance.py'),image_hashes=frame_hashes))
        mod,t=a.create_base(scene,info['fps'],(boxes,offsets,features));rows=[];seen=[0];valid_pairs=[0]
        def collect(tracks,dets,pred,min_iou,min_scores):
            pairs,b,h,ll,ov=a.pair_features(tracks,dets,pred,t.frame,info['fps'])
            for k,(i,j) in enumerate(pairs):
                q=bykey[scene,t.frame,tracks[i].id,float(ov[i,j]),dets[j].score].popleft();seen[0]+=1
                if int(q['label'])>=0:
                    bases.append(b[k]);histories.append(h[k]);lengths.append(ll[k]);labels.append(int(q['label']));scenes.append(scene);valid_pairs[0]+=int(b[k,-1]>0)
            return []
        mod.recovery_assign=collect
        for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            for q in t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[start:end]]):
                x,y,xx,yy=q.detection.xyxy;rows.append([frame,q.track_id,x,y,xx-x,yy-y,q.detection.score,-1,-1,-1])
        reference=np.loadtxt(ROOT/'neural_recovery_study/results/MOT17/trackers/none/data'/(scene+'.txt'),delimiter=',',ndmin=2);assert np.array_equal(np.asarray(rows),reference);checks[scene]=True
        invent.append(dict(sequence=scene,detections=len(boxes),valid_descriptors=int((features.sum(1)>0).sum()),candidate_pairs=seen[0],usable_pairs_with_valid_appearance=valid_pairs[0]));print(scene,'HSV extraction and causal template collection complete',flush=True)
    assert all(not v for v in bykey.values()) and len(labels)==517
    with np.load(ROOT/'neural_recovery_study/results/training_pairs.npz') as old:
        assert np.array_equal(np.stack(bases)[:,:15],old['base']) and np.array_equal(np.stack(histories),old['history']) and np.array_equal(np.asarray(labels),old['labels']) and np.array_equal(np.asarray(scenes),old['scenes'])
    np.savez_compressed(OUT/'training_pairs.npz',base=np.stack(bases),history=np.stack(histories),lengths=np.asarray(lengths,dtype=np.int64),labels=np.asarray(labels,dtype=np.int64),scenes=np.asarray(scenes));c.c.write(OUT/'feature_inventory.csv',invent)
    c.m.study.save_json(OUT/'data_checks.json',dict(all_seven_collection_controls_exact=checks,all_517_labels_and_original_features_identical=True,no_GT_in_crops_or_templates=True,templates_high_updates_only=True,feature_names=n.BASE_NAMES+['HSV_Bhattacharyya_similarity','appearance_valid'],descriptor='Central60% width,15%-85% height; HSV8x4x4 L1 histogram; high-only EMA.90/.10 templates. Simple color appearance, not learned person ReID.'))
    c.m.verify_frozen_sources()
if __name__=='__main__':main()
