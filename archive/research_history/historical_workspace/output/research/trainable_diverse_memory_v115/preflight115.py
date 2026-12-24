import common115 as c
import torch,numpy as np,json
from model115 import MemoryNet,slot_loss,natural_loss,view_loss
from model95 import load as loadteacher
r=c.reference.verify();teacherpath=next(z['path'] for z in r['models'] if z['seed']==20261203 and z['scene'] is None);teacher,_=loadteacher(teacherpath);torch.manual_seed(20261203);m=MemoryNet(teacher,2);assert sum(p.numel() for p in m.parameters() if p.requires_grad)==22500
B,K,S=2,3,8;p=torch.randn(B,K,26);q=torch.randn(B,12);mem=torch.nn.functional.normalize(torch.randn(B,K,S,512),dim=-1);cur=torch.nn.functional.normalize(torch.randn(B,2,512),dim=-1);meta=torch.zeros(B,K,S,2);mask=torch.ones(B,K,S,dtype=torch.bool)
with torch.no_grad():
 a,b=m.teacher(p,q);u,v=m(p,q,mem,meta,cur,mask);assert torch.equal(a,u) and torch.equal(b,v)
t=dict(pair=p,query=q,memory=mem,meta=meta,current=cur,mask=mask,allowed=torch.ones(B,K,dtype=torch.bool),pad=torch.ones(B,K,dtype=torch.bool),labels=torch.tensor([[1,0,-1],[0,0,0]]),slot_labels=torch.zeros(B,K,S,dtype=torch.long));t['slot_labels'][0,0,:3]=1;t['slot_labels'][0,2]=-1
L,_=natural_loss(m,t);aux=dict(memory=mem[:,0],meta=meta[:,0],current=cur,mask=mask[:,0],slot_labels=t['slot_labels'][:,0],labels=torch.tensor([1,0]));V,_=view_loss(m,aux);(L+V).backward();assert all(p.grad is None for p in m.teacher.parameters());assert m.projection.weight.grad.norm()>0 and m.slot[0].weight.grad.norm()>0
z=torch.randn(2,9,requires_grad=True);lab=torch.full((2,8),-1,dtype=torch.long);lab[0,:2]=torch.tensor([1,0]);loss=slot_loss(z,lab,torch.ones(2,8,dtype=torch.bool));loss.backward();assert torch.all(z.grad[0,2:8]==0) and torch.all(z.grad[1]==0)
rec=dict(trainable_parameters=22500,initial_residual_exact_teacher=True,projection_and_attention_backprop_nonzero=True,teacher_gradients_absent=True,unknown_slots_masked_not_negative=True,no_view_labels_invented=True)
c.save(c.OUT/'preflight.json',rec);print(rec)
