"""Verify broader-gate causal runtime, new scalers, frozen models and exact controls."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import runtime030 as e
n=e.n;HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))
plan=json.loads((OUT/'plan.json').read_text());summary=read('training_summary.csv')
with np.load(OUT/'training_pairs.npz') as f:b,h,lengths,scenes=f['base'],f['history'],f['lengths'],f['scenes']
assert len(summary)==7
for q in summary:
    fold=next(v for v in plan['folds'] if v['test']==q['test_scene']);path=HERE/'models'/(q['test_scene']+'_mlp030.pt');assert e.c.m.study.sha256(path)==q['checkpoint_sha256']
    saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['training_scenes']==fold['training'] and saved['validation_scenes']==fold['validation'] and saved['outer_test_scene'] not in fold['training']+fold['validation']
    train=np.flatnonzero(np.isin(scenes,fold['training']));scale=n.fit_scaler(b[train],h[train],lengths[train])
    for key,val in scale.items():assert np.allclose(val,saved['scaler'][key],rtol=0,atol=1e-7)
class Constant(nn.Module):
    def __init__(self,value):super().__init__();self.value=value
    def forward(self,b,h,l):return torch.full((len(b),),self.value)
scaler=dict(base_mean=np.zeros(15),base_std=np.ones(15),history_mean=np.zeros(6),history_std=np.ones(6));box=np.array([0.,0.,40.,100.]);shifted=box+np.array([16.,0.,16.,0.])
for kind,expected in [('iou030_cardinal',True),('iou030_lap',True),('mlp030',True)]:
    mod,t=e.create(30,kind,Constant(100.),scaler,.3);t.update([mod.Detection(box.copy(),.9)]);t.update([]);obs=t.update([mod.Detection(shifted.copy(),.2)]);assert bool(obs)==expected
mod,t=n.learned_tracker(30,'iou_lap050',threshold=.5);t.update([mod.Detection(box.copy(),.9)]);t.update([]);assert not t.update([mod.Detection(shifted.copy(),.2)])
mod,t=e.create(30,'mlp030',Constant(-100.),scaler,.3);t.update([mod.Detection(box.copy(),.9)]);t.update([]);assert not t.update([mod.Detection(shifted.copy(),.2)])
for name in ['iou030_cardinal','iou030_lap','mlp030']:
    mod,t=e.create(30,name,Constant(100.),scaler,.3)
    for _ in range(3):assert not t.update([mod.Detection(box.copy(),.2)])
# Actual expanded learned model must not use current/future observations in its history.
first=plan['folds'][0]['test'];saved=torch.load(HERE/'models'/(first+'_mlp030.pt'),map_location='cpu',weights_only=True);model=n.MLP();model.load_state_dict(saved['state_dict']);model.eval();scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()}
with np.load(e.c.OUT/'inputs/mot_ablation_pipeline/cache'/(first+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
original=e.features030;calls=[0]
def causal(tracks,dets,pred,frame,fps):
    for t in tracks:assert all(f<frame for f,_,_ in t.observed_history)
    calls[0]+=1;return original(tracks,dets,pred,frame,fps)
e.features030=causal;prefixes=[]
for corrupt in [False,True]:
    mod,t=e.create(30,'mlp030',model,scale,saved['threshold']);prefix=[]
    for frame,(a,z) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        obs=t.update([] if corrupt and frame>100 else [mod.Detection(v[:4].copy(),float(v[4])) for v in boxes[a:z]])
        if frame<=100:prefix.append([(q.track_id,tuple(q.detection.xyxy)) for q in obs])
    prefixes.append(prefix)
assert prefixes[0]==prefixes[1] and calls[0]>0;e.features030=original
checks=json.loads((OUT/'checks.json').read_text());assert len(checks['all_14_controls_byte_exact'])==14 and all(checks['all_14_controls_byte_exact'].values())
checks.update(all_train_only_scalers_recomputed=True,checkpoint_hashes_verified=True,IoU_043_pair_newly_admitted_by_030_only=True,MLP_abstention_control=True,no_low_score_births_added=True,actual_learned_future_prefix_invariance=True,history_strictly_past=True)
(OUT/'verification_checks.json').write_text(json.dumps(checks,indent=2));e.c.m.verify_frozen_sources()
print('PASS: seven new checkpoints/scalers, 14 unchanged output controls and broader-gate causal/abstention controls.')
