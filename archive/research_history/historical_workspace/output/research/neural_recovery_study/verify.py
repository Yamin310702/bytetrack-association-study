"""Verify causal runtime, history masking, fold isolation and real learned weights."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import runtime as n
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))
plan=json.loads((OUT/'plan.json').read_text());summary=read('training_summary.csv')
assert len(summary)==14
with np.load(OUT/'training_pairs.npz') as f:base,hist,lengths,scenes=f['base'],f['history'],f['lengths'],f['scenes']
for row in summary:
    test=row['test_scene'];kind=row['model'];fold=next(q for q in plan['outer_folds'] if q['test']==test)
    ck=HERE/'models'/(test+'_'+kind+'.pt');assert n.c.m.study.sha256(ck)==row['checkpoint_sha256']
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    assert set(saved['training_scenes'])==set(fold['training']) and set(saved['validation_scenes'])==set(fold['validation']) and test not in saved['training_scenes']+saved['validation_scenes']
    train=np.flatnonzero(np.isin(scenes,fold['training']));scaler=n.fit_scaler(base[train],hist[train],lengths[train])
    for key,value in scaler.items():assert np.allclose(value,np.asarray(saved['scaler'][key]),rtol=0,atol=1e-7)
    model=n.MLP() if kind=='mlp' else n.GRU();model.load_state_dict(saved['state_dict']);model.eval()
    if kind=='gru':
        b=torch.zeros((2,15));h=torch.randn((2,5,6));ll=torch.tensor([2,3]);other=h.clone()
        other[0,2:]=999.;other[1,3:]=-999.
        with torch.inference_mode():assert torch.allclose(model(b,h,ll),model(b,other,ll),atol=1e-7)
class Constant(nn.Module):
    def __init__(self,value):super().__init__();self.value=value
    def forward(self,b,h,l):return torch.full((len(b),),self.value)
scaler=dict(base_mean=np.zeros(15),base_std=np.ones(15),history_mean=np.zeros(6),history_std=np.ones(6))
box=np.array([0.,0.,40.,100.])
for kind,value,should_recover in [('mlp',-100.,False),('gru',-100.,False),('mlp',100.,True),('gru',100.,True)]:
    mod,t=n.learned_tracker(30,kind,Constant(value),scaler,.5)
    t.update([mod.Detection(box.copy(),.9)]);t.update([]);obs=t.update([mod.Detection(box.copy(),.2)])
    assert bool(obs)==should_recover
    if obs:assert obs[0].track_id==1
# Prefix invariance of actual learned tracker, plus no current/future history steps.
first=plan['outer_folds'][0]['test'];saved=torch.load(HERE/'models'/(first+'_gru.pt'),map_location='cpu',weights_only=True)
model=n.GRU();model.load_state_dict(saved['state_dict']);model.eval();scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()}
with np.load(n.c.OUT/'inputs/mot_ablation_pipeline/cache'/(first+'.npz')) as f:boxes,offsets=f['boxes'],f['offsets']
plain_features=n.features;calls=[0]
def causal(tracks,dets,pred,frame,fps):
    for track in tracks:assert all(f<frame for f,_,_ in track.observed_history)
    calls[0]+=1;return plain_features(tracks,dets,pred,frame,fps)
n.features=causal
outputs=[]
for corrupt_future in [False,True]:
    mod,t=n.learned_tracker(30,'gru',model,scale,saved['threshold']);prefix=[]
    for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        segment=[] if corrupt_future and frame>100 else [mod.Detection(d[:4].copy(),float(d[4])) for d in boxes[a:b]]
        obs=t.update(segment)
        if frame<=100:prefix.append([(q.track_id,tuple(q.detection.xyxy)) for q in obs])
    outputs.append(prefix)
assert outputs[0]==outputs[1] and calls[0]>0
n.features=plain_features
n.c.m.verify_frozen_sources()
checks=json.loads((OUT/'checks.json').read_text());checks.update(all_scalers_recomputed_train_only=True,all_checkpoint_hashes_verified=True,GRU_padding_invariance=True,reject_all_and_accept_one_runtime_controls=True,actual_GRU_future_prefix_invariance=True,history_inputs_strictly_past=True)
(OUT/'verification_checks.json').write_text(json.dumps(checks,indent=2))
print('PASS: 14 checkpoints/scalers, disjoint folds, GRU padding, abstention and strict past-only runtime verified.')
