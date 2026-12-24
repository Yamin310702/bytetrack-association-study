"""Frozen official OSNet x0.25 MSMT17-combineall encoder; no torchvision dependency."""
import importlib.util,json,time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
HERE=Path(__file__).resolve().parent
WEIGHTS=HERE/'weights/osnet_x0_25_msmt17.pth'
def build():
 spec=importlib.util.spec_from_file_location('pinned_official_osnet',HERE/'vendor/osnet.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 state=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
 model=module.osnet_x0_25(num_classes=state['classifier.weight'].shape[0],pretrained=False)
 model.load_state_dict(state,strict=True);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 return model

def crop(image,box):
 left,top,right,bottom=box;x1=max(0,int(np.floor(left)));y1=max(0,int(np.floor(top)));x2=min(image.shape[1],int(np.ceil(right)));y2=min(image.shape[0],int(np.ceil(bottom)))
 if x2-x1<4 or y2-y1<8:return None
 return image[y1:y2,x1:x2]
def preprocess(bgr):
 rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);image=Image.fromarray(rgb).resize((128,256),Image.Resampling.BILINEAR)
 array=np.asarray(image,dtype=np.float32)/255.
 array=np.subtract(array,np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
 return torch.from_numpy(np.ascontiguousarray(array.transpose(2,0,1)))
def hsv_full(bgr):
 hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV);hist=cv2.calcHist([hsv],[0,1,2],None,[8,4,4],[0,180,0,256,0,256]).reshape(-1);hist/=float(hist.sum());return hist
if __name__=='__main__':
 torch.set_num_threads(4);model=build();image=np.full((160,80,3),100,dtype=np.uint8);x=torch.stack([preprocess(image)]*32)
 with torch.inference_mode():
  model(x);t=time.perf_counter();v=model(x);seconds=time.perf_counter()-t
 assert v.shape==(32,512) and torch.isfinite(v).all() and torch.allclose(v[0],v[1])
 print(dict(output_shape=list(v.shape),batch32_seconds=seconds,trained_classes=model.classifier.weight.shape[0],frozen=not any(p.requires_grad for p in model.parameters())))
