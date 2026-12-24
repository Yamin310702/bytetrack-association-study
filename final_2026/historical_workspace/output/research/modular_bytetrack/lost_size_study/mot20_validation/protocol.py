"""Freeze F1 and the four MOT20 train sequences before new inference/results."""
import configparser,csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent
OUT=HERE/'results';DATA=Path('/Users/yaminmyataung/Downloads/MOT20/train')
SCENES=('MOT20-01','MOT20-02','MOT20-03','MOT20-05')
ARGS=dict(imgsz=640,conf=.10,iou=.70,classes=[0],max_det=1000,device='cpu',rect=False,verbose=False,augment=False,save=False)
METHODS={'E1_gap1':dict(low_recovery_gap=1,hold_lost_size=False),
         'F1_lost_size_hold':dict(low_recovery_gap=1,hold_lost_size=True)}
WEIGHTS=PROJECT/'yolov8n_study/weights/yolov8n.pt'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2))
def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:path.write_text('');return
    keys=list(dict.fromkeys(k for q in rows for k in q))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def sources():
    files=[STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py',
           PROJECT/'ambiguity_recovery/ambiguity.py',PROJECT/'ambiguity_recovery/recovery_tracker.py',
           HERE/'protocol.py',HERE/'detect_mot20.py',HERE/'run.py',
           PROJECT.parent/'custom_opencv_tracker/all_scenes.py']
    files+=list((PROJECT.parent/'custom_opencv_tracker/full_video_study/vendor/trackeval').rglob('*.py'))
    return {str(p):sha(p) for p in sorted(set(files))}


def inventory():
    result=[]
    for scene in SCENES:
        folder=DATA/scene;cfg=configparser.ConfigParser();assert cfg.read(folder/'seqinfo.ini')
        s=cfg['Sequence'];n=int(s['seqLength']);image_dir=folder/s['imDir'];listing=[]
        for f in range(1,n+1):
            p=image_dir/f'{f:06d}{s["imExt"]}';assert p.is_file(),p
            st=p.stat();listing.append(f'{p.name},{st.st_size},{st.st_mtime_ns}')
        gt=folder/'gt/gt.txt';assert gt.is_file()
        result.append(dict(sequence=scene,frames=n,fps=int(s['frameRate']),width=int(s['imWidth']),
            height=int(s['imHeight']),image_dir=str(image_dir),extension=s['imExt'],gt=str(gt),
            GT_sha256=sha(gt),seqinfo_sha256=sha(folder/'seqinfo.ini'),
            image_listing_sha256=hashlib.sha256('\n'.join(listing).encode()).hexdigest()))
    assert sum(q['frames'] for q in result)==8931
    return result


def freeze():
    OUT.mkdir(exist_ok=True)
    previous=json.loads((STUDY/'results/plan.json').read_text())
    for p in [STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py']:
        assert sha(p)==previous['source_sha256'][str(p)],('MOT17-tested source changed',p)
    plan=dict(date='2026-11-29',dataset='MOT20 train, all four public training scenes/all 8931 frames',scenes=list(SCENES),
        methods=METHODS,detector_arguments=ARGS,weights_sha256=sha(WEIGHTS),
        buffer='max_missed=sourceFPS, identical one-second policy from MOT17',
        fixed='Same F1 helper/tracker as MOT17; no thresholds, gates, margin, model weights or tracker changes',
        primary_metrics=['IDF1','HOTA'],secondary_metrics=['FP','FN','IDSW','Frag','low_visibility_recall_pct'],
        selection='All four scenes specified before inference; report every scene and all metrics even if negative',
        interpretation='Cross-dataset follow-up. MOT20 was previously inspected with other detector/tracker experiments; not a pristine unseen holdout, no detector-pretraining-disjointness claim.',
        GT='Inventory/evaluation only. Detector gets pixels, tracker gets cached detections.',
        source_sha256=sources(),input_inventory=inventory())
    target=OUT/'frozen_plan.json'
    if target.exists():assert json.loads(target.read_text())==plan,'Frozen plan mismatch; no overwrite'
    else:save(target,plan)
    print('Frozen:',len(SCENES),'scenes / 8931 frames; original F1 sources verified.',flush=True)
    return plan


def verify(check_inventory=True):
    plan=json.loads((OUT/'frozen_plan.json').read_text())
    assert plan['source_sha256']==sources(),'Frozen source changed'
    assert plan['weights_sha256']==sha(WEIGHTS)
    assert plan['methods']==METHODS and plan['detector_arguments']==ARGS
    if check_inventory:assert plan['input_inventory']==inventory(),'Dataset changed'
    return plan


if __name__=='__main__':freeze()
