"""Pinned official tracker, frozen declared config, and shared detector ONLY."""
from common_bounded import *
from types import SimpleNamespace

OFFICIAL_CONFIG=dict(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False)
PAIR_ORDER=[['official','combined'],['combined','official'],['combined','official'],['official','combined']]

def detector_state_digest(detector):
    return exact_digest({k:v for k,v in detector.state_dict().items()})

def load_detector_only(device):
    joint,_=base.load_motion(ASSETS/M['checkpoint'])  # CPU load of SAME weights
    detector=joint.detector;head=detector.model[-1]
    keys=[k for k,h in head._forward_pre_hooks.items() if getattr(h,'__self__',None) is joint and getattr(h,'__name__','')=='_capture']
    assert len(keys)==1,'Expected only the known V138 capture hook.'
    for k in keys:
        head._forward_pre_hooks.pop(k)
        head._forward_pre_hooks_with_kwargs.pop(k,None)
    joint.detector=None;del joint  # no motion head/ranker/OSNet on official GPU
    return detector.to(device).eval().requires_grad_(False)

def detect_official(detector,x,tr,device):
    raw=detector(x.to(device));pred=raw[0] if isinstance(raw,(tuple,list)) else raw
    del raw
    d=base.non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0]
    del pred
    a=d[:,:5].cpu().numpy().copy();del d
    a[:,[0,2]]=(a[:,[0,2]]-tr['left'])/tr['sx'];a[:,[1,3]]=(a[:,[1,3]]-tr['top'])/tr['sy']
    a[:,[0,2]]=np.clip(a[:,[0,2]],0,tr['w']);a[:,[1,3]]=np.clip(a[:,[1,3]],0,tr['h'])
    return a[(a[:,2:4]>a[:,:2]).all(1)]

def new_official(fps):
    base.OFFICIAL['basetrack'].BaseTrack._count=0
    return base.OFFICIAL['byte_tracker'].BYTETracker(SimpleNamespace(**OFFICIAL_CONFIG),frame_rate=fps)

def official_step(tracker,d,tr):
    return tracker.update(d.copy(),[tr['h'],tr['w']],[tr['h'],tr['w']])

def official_export(frame,tracks):
    return [[frame,int(t.track_id),*t.tlwh,float(t.score),-1,-1,-1] for t in tracks]

def warm_detector(detector,device):
    with torch.inference_mode():
        for _ in range(2):detector(torch.zeros((1,3,640,640),device=device))
    base.sync(device)

def method_name(arm,seed):return 'Official_ByteTrack' if arm=='official' else f'Combined_s{seed}'

def vendor_fingerprint():
    return {str(p.relative_to(ASSETS)):base.digest(p) for p in sorted((ASSETS/'code/official_vendor').glob('*.py'))}
