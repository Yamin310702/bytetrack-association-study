import common88 as a
import torch,numpy as np,copy
from torch import nn
from torch.nn import functional as F
from model82 import JointMotion
from net84 import tensors as basetensors

class Motion(nn.Module):
 def __init__(self,pretrained):
  super().__init__();self.visual_norm=copy.deepcopy(pretrained.visual_norm);self.motion_head=copy.deepcopy(pretrained.motion_head)
 def forward(self,old,current,norm,dt):
  old=F.normalize(old,dim=1);current=F.normalize(current,dim=1);v=self.visual_norm(torch.cat((old,current,current-old),1));return 2*torch.tanh(self.motion_head(torch.cat((v,norm,dt[:,None]),1)))
 def motion_from_p3(self,*args,**kwargs):return JointMotion.motion_from_p3(self,*args,**kwargs)

def token(feature,boxes,tr):
 from model82 import shared
 bb=torch.as_tensor(np.array(boxes,np.float32));bb[:,[0,2]]=(bb[:,[0,2]]*tr['sx']+tr['left'])/640;bb[:,[1,3]]=(bb[:,[1,3]]*tr['sy']+tr['top'])/640;wh=bb[:,2:]-bb[:,:2];ctr=(bb[:,2:]+bb[:,:2])/2;region=torch.cat((ctr-wh,ctr+wh),1);raw=shared.sample_regions(feature,torch.zeros(len(bb),dtype=torch.long),region).reshape(-1,64,3,3).mean((-1,-2));return raw,torch.cat((ctr,wh),1)

class JointNet(nn.Module):
 def __init__(self,pretrained,mean,std):
  super().__init__();self.motion=Motion(pretrained);self.motion.requires_grad_(True);self.proj=nn.Linear(512,32,bias=False);self.attention=nn.Sequential(nn.Linear(67,16),nn.ReLU(),nn.Linear(16,1,bias=False));self.identity=nn.Sequential(nn.Linear(82,32),nn.ReLU(),nn.Linear(32,1));self.no_match=nn.Sequential(nn.Linear(10,16),nn.ReLU(),nn.Linear(16,1));nn.init.zeros_(self.identity[-1].weight);nn.init.zeros_(self.identity[-1].bias);nn.init.zeros_(self.no_match[-1].weight);nn.init.zeros_(self.no_match[-1].bias);self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32));self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
 def forward(self,memory,quality,memory_mask,candidates,geometry,candidate_mask,old_roi,current_roi,norm,dt,source_box,kf_centre,candidate_boxes,base_reward,allowed,gap,prediction_wh):
  disp=self.motion(old_roi,current_roi,norm,dt);wh=(source_box[:,2:]-source_box[:,:2]).clamp_min(1.);ctr=(source_box[:,2:]+source_box[:,:2])/2;neural=ctr+disp*wh;blend=torch.where(((gap>=1)&(gap<=4))[:,None],.75*kf_centre+.25*neural,kf_centre);cc=(candidate_boxes[:,:,:2]+candidate_boxes[:,:,2:])/2;delta=(cc-blend[:,None,:])/wh[:,None,:];ndelta=(cc-neural[:,None,:])/wh[:,None,:];g=geometry.clone();pb=torch.cat((blend-prediction_wh/2,blend+prediction_wh/2),1);inter=(torch.minimum(pb[:,None,2:],candidate_boxes[:,:,2:])-torch.maximum(pb[:,None,:2],candidate_boxes[:,:,:2])).clamp_min(0).prod(-1);ca=(candidate_boxes[:,:,2:]-candidate_boxes[:,:,:2]).clamp_min(0).prod(-1);g[:,:,0]=inter/(prediction_wh.prod(-1)[:,None]+ca-inter).clamp_min(1e-6);g[:,:,1:3]=delta;g[:,:,7]=torch.linalg.vector_norm(delta,dim=-1)
  m=F.normalize(self.proj(memory),dim=-1);c=F.normalize(self.proj(candidates),dim=-1);mm=m[:,None,:,:].expand(-1,c.shape[1],-1,-1);zz=c[:,:,None,:].expand(-1,-1,m.shape[1],-1);qq=quality[:,None,:,:].expand(-1,c.shape[1],-1,-1).clone();qq[:,:,:,2]=qq[:,:,:,2].clamp(0,5)/5;att=self.attention(torch.cat(((mm-zz).abs(),mm*zz,qq),-1)).squeeze(-1).masked_fill(~memory_mask[:,None,:],-1e4).softmax(-1);pooled=(att[:,:,:,None]*mm).sum(2);raw=torch.einsum('bsd,bcd->bcs',memory,candidates);mx=raw.masked_fill(~memory_mask[:,None,:],-2).max(-1).values;avg=(raw*memory_mask[:,None,:]).sum(-1)/memory_mask.sum(-1)[:,None];last=raw.gather(-1,(memory_mask.sum(-1)-1)[:,None,None].expand(-1,c.shape[1],1)).squeeze(-1);dot=(pooled*c).sum(-1);count=(memory_mask.sum(-1).float()/8)[:,None].expand_as(dot);stdg=((g-self.mean)/self.std).clamp(-10,10);x=torch.cat(((pooled-c).abs(),pooled*c,dot[:,:,None],mx[:,:,None],avg[:,:,None],last[:,:,None],count[:,:,None],stdg,ndelta.clamp(-10,10),disp[:,None,:].expand(-1,c.shape[1],-1),torch.ones_like(dot)[:,:,None]),-1);assert x.shape[-1]==82;pair=self.identity(x).squeeze(-1)
  mask=allowed&candidate_mask;num=mask.sum(1);top=mx.masked_fill(~mask,-2).topk(2,dim=1).values;min_dist=g[:,:,7].masked_fill(~mask,10.).min(1).values;min_nd=torch.linalg.vector_norm(ndelta,dim=-1).masked_fill(~mask,10.).min(1).values;maxbase=base_reward.masked_fill(~mask,-10).max(1).values;q=torch.stack((dt,memory_mask.sum(1)/8,(quality[:,:,0]*memory_mask).sum(1)/memory_mask.sum(1),quality[:,:,2].masked_fill(~memory_mask,100).min(1).values.clamp(0,5)/5,top[:,0],torch.where(num>1,top[:,0]-top[:,1],torch.zeros_like(dt)),maxbase.clamp(-10,10),torch.log1p(num.float()),min_dist.clamp(0,10),min_nd.clamp(0,10)),1);nomatch=self.no_match(q).squeeze(-1);residual=pair-nomatch[:,None];score=base_reward+.25*residual;return dict(displacement=disp,residual=residual,scores=score,pair=pair,no_match=nomatch)

def tensors(rows):
 x=basetensors(rows);B=len(rows);cb=np.zeros((B,8,4),np.float32);br=np.zeros((B,8),np.float32);al=np.zeros((B,8),bool)
 for i,r in enumerate(rows):n=len(r['candidates']);cb[i,:n]=r['candidate_boxes'];br[i,:n]=r['base_reward'];al[i,:n]=r['allowed']
 for k in ['old_roi','current_roi','norm','dt','source_box','kf_centre','gap','prediction_wh']:x[k]=torch.as_tensor(np.array([r[k] for r in rows]),dtype=torch.float32)
 x.update(candidate_boxes=torch.tensor(cb),base_reward=torch.tensor(br),allowed=torch.tensor(al));return x

def load(path,pretrained):
 d=torch.load(path,map_location='cpu',weights_only=False);m=JointNet(pretrained,d['mean'],d['std']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d
