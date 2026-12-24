"""Only tensor lifetimes change; all FP32 inference expressions stay identical."""
from common_bounded import *

def assert_fp32(*modules):
    for module in modules:
        assert all(not p.requires_grad and p.dtype==torch.float32 for p in module.parameters()),'Frozen FP32 parameters required.'
        assert all(not b.is_floating_point() or b.dtype==torch.float32 for b in module.buffers()),'FP32 floating buffers required.'

def detect_cleanup(model,x,tr,device):
    raw=model.detector(x.to(device))
    feature=model.features[0].detach().clone()  # original copy; keep it for motion
    # _capture repopulates this tuple on every detector forward. motion_from_p3
    # uses the explicit maps passed to it, not this diagnostic capture tuple.
    model.features=None
    pred=raw[0] if isinstance(raw,(tuple,list)) else raw
    del raw  # auxiliary head outputs are no longer needed; pred stays alive
    d=base.non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0]
    del pred
    a=d[:,:5].cpu().numpy().copy()
    del d
    a[:,[0,2]]=(a[:,[0,2]]-tr['left'])/tr['sx'];a[:,[1,3]]=(a[:,[1,3]]-tr['top'])/tr['sy']
    a[:,[0,2]]=np.clip(a[:,[0,2]],0,tr['w']);a[:,[1,3]]=np.clip(a[:,[1,3]],0,tr['h'])
    return a[(a[:,2:4]>a[:,:2]).all(1)],feature

def appearance_cleanup(model,image,boxes,device):
    result=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
    for k,a in enumerate(boxes):
        crop=base.encoder.crop(image,a[:4])
        if crop is not None:valid.append(k);inputs.append(base.encoder.preprocess(crop))
    for start in range(0,len(inputs),64):
        batch=torch.stack(inputs[start:start+64]).to(device)
        # Same forward, normalize and device-to-host arithmetic/order as V138.
        result[valid[start:start+64]]=torch.nn.functional.normalize(model(batch),dim=1).cpu().numpy()
        del batch  # do not retain the preceding CUDA batch during next upload
    return result

def capture_stats(model):
    tensors=tuple(model.features) if model.features is not None else ()
    seen=set();size=0
    for t in tensors:
        storage=t.untyped_storage();key=(str(t.device),storage.data_ptr(),storage.nbytes())
        if key not in seen:size+=storage.nbytes();seen.add(key)
    return dict(detector_capture_tensors=len(tensors),detector_capture_bytes=size)
