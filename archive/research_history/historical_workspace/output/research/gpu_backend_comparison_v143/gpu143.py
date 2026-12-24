import common143 as c
import torch,numpy as np,time
DEVICE=torch.device('mps')
def sync():torch.mps.synchronize()
def timed(fn):
 sync();t=time.perf_counter_ns();r=fn();sync();return r,(time.perf_counter_ns()-t)/1e6
class BaseGPU(torch.nn.Module):
 def __init__(self,m):super().__init__();self.model=m.to(DEVICE).eval().requires_grad_(False)
 def forward(self,p,q):
  a,b=self.model(p.to(DEVICE),q.to(DEVICE));return a.cpu(),b.cpu()
class FrozenGPU(torch.nn.Module):
 def __init__(self,m):super().__init__();self.model=m.to(DEVICE).eval().requires_grad_(False)
 def continuity_logit(self,x,s):return self.model.continuity_logit(x.to(DEVICE),s.to(DEVICE)).cpu()
 def identity_logit(self,x):return self.model.identity_logit(x.to(DEVICE)).cpu()
def ranker(m):
 m=m.to(DEVICE).eval().requires_grad_(False)
 def fn(p,q):
  a,b=m(torch.from_numpy(p).to(DEVICE),torch.from_numpy(q).to(DEVICE));return a.cpu().numpy(),b.cpu().numpy()
 return fn
def encode(enc,m,image,boxes):
 vec=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
 for k,a in enumerate(boxes):
  crop=enc.crop(image,a[:4])
  if crop is not None:valid.append(k);inputs.append(enc.preprocess(crop))
 for st in range(0,len(inputs),64):vec[valid[st:st+64]]=torch.nn.functional.normalize(m(torch.stack(inputs[st:st+64]).to(DEVICE)),dim=1).cpu().numpy()
 return vec
def corrections(m,t,maps,current,tr,fps,alpha=.25):
 f=t.frame+1;tracks=[q for q in t.tracks if q.confirmed and q.state=='lost' and 1<=f-q.last_seen-1<=4 and q.last_seen in maps]
 if not tracks:return {},[]
 frames=sorted({q.last_seen for q in tracks});assert all(ff<f for ff in frames);past=torch.cat([maps[ff] for ff in frames]);ix=torch.tensor([frames.index(q.last_seen) for q in tracks],device=DEVICE);boxes=np.stack([q.box for q in tracks]).astype(np.float32);norm=boxes.copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/640;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/640;dt=torch.tensor([(f-q.last_seen)/fps for q in tracks],dtype=torch.float32,device=DEVICE);delta=m.motion_from_p3(past,current,torch.tensor(norm,device=DEVICE),dt,ix).cpu().numpy();centres={}
 for q,dis,box in zip(tracks,delta,boxes):
  neural=(box[:2]+box[2:])/2+dis*(box[2:]-box[:2]);kf=(q.filter.F@q.filter.x)[:2];centres[q.id]=(1-alpha)*kf+alpha*neural
 return centres,[]
