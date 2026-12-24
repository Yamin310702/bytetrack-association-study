"""Same custom tracker, two archived detector pipelines on identical MOT17 half-val frames."""
import csv
import configparser
import importlib.util
import json
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('detector_swap_context',ROOT/'professor_aligned_study/run_study.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
m=c.m
ARCHIVE=ROOT/'official_controlled_comparison_review'
OUT=HERE/'results'
METHODS=('zoo_s_pipeline','mot_ablation_pipeline')

def main():
    cv2.setNumThreads(2);m.verify_frozen_sources();OUT.mkdir(parents=True,exist_ok=True)
    split=json.loads((ARCHIVE/'split_info.json').read_text())
    archive_info=json.loads((ARCHIVE/'cache_info.json').read_text())
    env=json.loads((ARCHIVE/'environment.json').read_text())
    originals={i['name']:i for benchmark,_,infos in m.datasets() if benchmark=='MOT17' for i in infos}
    infos=[];gt_checks={};cache_hashes={};input_stats=[]
    common=OUT/'common_gt'
    # Keep the full-precision local GT slice for both pipelines. Archive geometry
    # and IDs must match; its visibility column was rounded to 8 decimal places.
    for scene,s in split.items():
        first,n=s['first_original_frame'],s['validation_frames']
        original=np.loadtxt(originals[scene]['gt'],delimiter=',',ndmin=2)
        gt=original[(original[:,0]>=first)&(original[:,0]<first+n)].copy();gt[:,0]-=first-1
        archived=np.loadtxt(ARCHIVE/'gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        a=gt[np.lexsort((gt[:,1],gt[:,0]))];b=archived[np.lexsort((archived[:,1],archived[:,0]))]
        assert a.shape==b.shape and np.array_equal(a[:,:8],b[:,:8]),('GT geometry/ID mismatch',scene)
        visibility_delta=float(np.max(np.abs(a[:,8]-b[:,8])))
        assert visibility_delta<=5.01e-9
        gt_checks[scene]=dict(geometry_ids_marks_classes_exact=True,archive_visibility_max_rounding_delta=visibility_delta)
        target=common/scene/'gt/gt.txt';target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('w',newline='') as f:csv.writer(f).writerows(gt)
        config=configparser.ConfigParser();config['Sequence']=dict(name=scene,imDir='img1',frameRate=str(s['fps']),seqLength=str(n),imWidth=str(s['width']),imHeight=str(s['height']),imExt='.jpg')
        with (common/scene/'seqinfo.ini').open('w') as f:config.write(f)
        infos.append(dict(name=scene,frames=n,fps=s['fps'],first_original_frame=first,width=s['width'],height=s['height']))
    plan=dict(scope='Exploratory archived-detection replay, same 7 MOT17 half-val windows (2652 frames), tracker reset at each window. Not full-scene or MOT20 validation.',
        intervention='Swap detector pipeline only. Same unchanged custom OpenCV tracker fixed-.10, high .60, IoUs .30/.50, original Kalman Q/R, one-second retention, no extra recovery/appearance/low births.',
        zoo='Local YOLOX-S OpenCV Zoo, RGB 640 square adapter, NMS .50, original per-frame .10 caches.',
        mot='Archived YOLOX-X ablation detections, reported pretrained checkpoint bytetrack_ablation.pth.tar (hash in archive), 800x1440 input, NMS .70, FP16 fused GPU inference, cached .01 then score-filtered to .10.',
        attribution='This changes detector architecture, training/domain, input size, precision and postprocessing together. It identifies a detector-pipeline effect, not the isolated benefit of training or resolution.',
        archived_inference='Original GPU inference is not rerun here; cached outputs, checkpoint hash and split metadata are verified/reused. No local trained-model deployment is claimed.',
        coordinate_conversion='Multiply objectness*class probability in float32, divide input-space xyxy by min(800/height,1440/width) in float32 as official tracker does, then use custom float64 Kalman.',
        gt='Same local full-precision GT slice for both; archive first eight GT columns exact, visibility-only rounding <=5.01e-9 recorded.',
        data_status='Half-val data were inspected previously. Archive reports ablation checkpoint; official model zoo describes CrowdHuman+MOT17 half-train training. Not independent validation.',
        split=split,checkpoint_sha256=env['checkpoint_sha256'],
        sources={str(p):m.study.sha256(p) for p in (Path(__file__),m.PROJECT/'tracker.py',c.BASE/'run_corrected.py',c.BASE/'identity_safe.py',ARCHIVE/'split_info.json',ARCHIVE/'environment.json')},
        references=['https://github.com/ifzhang/ByteTrack#model-zoo','https://github.com/ifzhang/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/yolox/tracker/byte_tracker.py'])
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:m.study.save_json(path,plan)
    original_root=m.PROJECT/'all_scenes_results'
    for method in METHODS:
        work=OUT/'inputs'/method; (work/'cache').mkdir(parents=True,exist_ok=True)
        for link,target in {'gt':common,'metrics.csv':original_root/'metrics.csv'}.items():
            p=work/link
            if not p.exists():p.symlink_to(target.resolve(),target_is_directory=target.is_dir())
        for info in infos:
            scene=info['name'];n=info['frames'];first=info['first_original_frame']
            if method=='zoo_s_pipeline':
                source=original_root/'cache'/(scene+'.npz')
                meta=json.loads(source.with_suffix('.json').read_text());assert m.study.sha256(source)==meta['cache_sha256']
                with np.load(source) as d:full,off=d['boxes'],d['offsets']
                a,b=off[first-1],off[first-1+n]
                boxes=full[a:b].copy();offsets=off[first-1:first+n].copy()-a
                source_hash=meta['cache_sha256']
            else:
                source=ARCHIVE/'cache'/(scene+'.npz');source_hash=m.study.sha256(source)
                assert source_hash==archive_info[scene]['cache_sha256']
                with np.load(source) as d:
                    raw=d['boxes'].copy();off=d['offsets'].copy();signature=json.loads(d['signature'].item())
                assert signature['checkpoint_sha256']==env['checkpoint_sha256'] and signature['test_size']==[800,1440]
                assert signature['split']['first_original_frame']==first and len(off)==n+1
                assert raw.dtype==np.float32 and raw.shape[1]==7 and np.all(raw[:,6]==0)
                scale=min(signature['test_size'][0]/info['height'],signature['test_size'][1]/info['width'])
                original_coordinates=raw[:,:4].copy();original_coordinates/=scale
                scores=raw[:,4]*raw[:,5]
                segments=[];offsets=[0]
                for a,b in zip(off[:-1],off[1:],strict=True):
                    eligible=scores[a:b]>=.10
                    rows=np.c_[original_coordinates[a:b][eligible],scores[a:b][eligible]].astype(float)
                    segments.append(rows);offsets.append(offsets[-1]+len(rows))
                boxes=np.vstack(segments);offsets=np.asarray(offsets,dtype=np.int64)
                assert m.study.sha256(source)==source_hash
            assert len(offsets)==n+1 and offsets[0]==0 and offsets[-1]==len(boxes)
            assert np.isfinite(boxes).all() and np.all(boxes[:,2:4]>boxes[:,:2]) and np.all(boxes[:,4]>=.10)
            target=work/'cache'/(scene+'.npz');np.savez_compressed(target,boxes=boxes,offsets=offsets)
            cache_hashes[f'{scene}/{method}']=dict(source_sha256=source_hash,normalized_sha256=m.study.sha256(target))
            tracker=m.original.Tracker('fixed-010',buffer=info['fps']);rows=[]
            for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                obs=tracker.update([m.original.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]])
                assert len({o.track_id for o in obs})==len(obs) and len({id(o.detection) for o in obs})==len(obs)
                for o in obs:
                    x,y,r,bottom=o.detection.xyxy
                    rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
            export=OUT/'MOT17/trackers'/method/'data'/(scene+'.txt');export.parent.mkdir(parents=True,exist_ok=True)
            with export.open('w',newline='') as f:csv.writer(f).writerows(rows)
            m.study.save_json(export.with_suffix('.json'),dict(prediction_sha256=m.study.sha256(export),cache_sha256=m.study.sha256(target)))
            input_stats.append(dict(sequence=scene,method=method,frames=n,first_original_frame=first,input_boxes=len(boxes),output_boxes=len(rows)))
            print(scene,method,'same custom tracker replayed',flush=True)
    metrics=[]
    for method in METHODS:
        m.VARIANTS=(method,)
        metrics.extend(c.evaluation.evaluate(OUT,'MOT17',OUT/'inputs'/method,infos))
        c.write(OUT/'metrics.csv',metrics)
        c.write(OUT/'combined_metrics.csv',[r for r in metrics if r['sequence']=='COMBINED_SEQ'])
    assert len(metrics)==16 and sum(i['frames'] for i in infos)==2652
    for r in metrics:assert np.isclose(r['IDF1'],200*r['IDTP']/(2*r['IDTP']+r['IDFN']+r['IDFP']))
    c.write(OUT/'input_counts.csv',input_stats)
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json',dict(GT_comparison=gt_checks,cache_hashes=cache_hashes,
        same_original_frame_windows=True,same_tracker_and_settings=True,original_sources_unchanged=True,
        unique_outputs=True,audited_identity=True,metric_rows=16,total_frames_per_pipeline=2652,
        no_MOT20_or_live_deployment_claim=True))
    for r in metrics:
        if r['sequence']=='COMBINED_SEQ':print(r,flush=True)

if __name__=='__main__':main()
