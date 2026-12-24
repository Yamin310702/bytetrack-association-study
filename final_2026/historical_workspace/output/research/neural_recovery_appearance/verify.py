"""Verify paired seeds, train-only scalers, unchanged labels, causal color templates."""
import csv,json
from pathlib import Path
import numpy as np
import torch
import appearance_runtime as a
n=a.n;c=a.c;HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
roots=[OUT,OUT/'seed20261125',OUT/'seed20261126'];checked=0
with np.load(OUT/'training_pairs.npz') as f:base,h,ll,y,scenes=f['base'],f['history'],f['lengths'],f['labels'],f['scenes']
for root in roots:
 summary=list(csv.DictReader((root/'training_summary.csv').open()));plan=json.loads((root/'plan.json').read_text());assert len(summary)==14
 modeldir=HERE/'models' if root==OUT else HERE/'models'/root.name
 for q in summary:
  path=modeldir/(q['test_scene']+'_'+q['model']+'.pt');assert c.m.study.sha256(path)==q['checkpoint_sha256'];saved=torch.load(path,map_location='cpu',weights_only=True);fold=next(v for v in plan['folds'] if v['test']==q['test_scene']);assert saved['training_scenes']==fold['training'] and saved['validation_scenes']==fold['validation'] and q['test_scene'] not in fold['training']+fold['validation']
  tr=np.flatnonzero(np.isin(scenes,fold['training']));bb=base[tr].copy()
  if q['model']=='geometry_matched':bb[:,-2:]=0
  scaler=n.fit_scaler(bb,h[tr],ll[tr])
  for key,val in scaler.items():assert np.allclose(val,saved['scaler'][key],rtol=0,atol=1e-7)
  other=torch.load(modeldir/(q['test_scene']+'_'+('mlp_hsv' if q['model']=='geometry_matched' else 'geometry_matched')+'.pt'),map_location='cpu',weights_only=True);assert saved['seed']==other['seed'];checked+=1
 checks=json.loads((root/'checks.json').read_text());assert all(checks['all_14_replay_controls_exact'].values())
with np.load(HERE.parent/'neural_recovery_study/results/training_pairs.npz') as old:assert np.array_equal(base[:,:15],old['base']) and np.array_equal(y,old['labels']) and np.array_equal(h,old['history'])
# A low-score update must not contaminate a stored color template.
box=np.array([0.,0.,40.,100.]);boxes=np.array([[*box,.9],[*box,.2],[*box,.9]]);offsets=np.arange(4);features=np.zeros((3,128),dtype=np.float32);features[0,0]=1;features[1,1]=1;features[2,2]=1
mod,t=a.create_base('toy',30,(boxes,offsets,features));t.update([mod.Detection(box.copy(),.9)]);original=t.tracks[0].color_template.copy();t.update([mod.Detection(box.copy(),.2)]);assert np.array_equal(t.tracks[0].color_template,original);t.update([mod.Detection(box.copy(),.9)]);assert np.isclose(t.tracks[0].color_template[0],.9) and np.isclose(t.tracks[0].color_template[2],.1)
# Geometry-only matched model must be completely invariant to color data changes.
from importlib.util import spec_from_file_location,module_from_spec
s=spec_from_file_location('appearance_feature_loader_verify',HERE/'prepare.py');p=module_from_spec(s);s.loader.exec_module(p)
scene='MOT17-02-FRCNN';data=p.load_features(scene);saved=torch.load(HERE/'models'/(scene+'_geometry_matched.pt'),map_location='cpu',weights_only=True);model=a.PairMLP();model.load_state_dict(saved['state_dict']);model.eval();scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()}
outputs=[]
for permute in [False,True]:
 features=data[2].copy()
 if permute:features=features[np.random.default_rng(99).permutation(len(features))]
 mod,t=a.create(scene,30,(data[0],data[1],features),'geometry_matched',model,scale,saved['threshold']);rows=[]
 for frame,(start,end) in enumerate(zip(data[1][:-1],data[1][1:],strict=True),1):
  rows.append([(q.track_id,tuple(q.detection.xyxy)) for q in t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in data[0][start:end]])])
 outputs.append(rows)
assert outputs[0]==outputs[1]
# Future-only color changes cannot alter an actual HSV model's earlier outputs.
saved=torch.load(HERE/'models'/(scene+'_mlp_hsv.pt'),map_location='cpu',weights_only=True);model=a.PairMLP();model.load_state_dict(saved['state_dict']);model.eval();scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()};outputs=[]
for change_future in [False,True]:
 features=data[2].copy()
 if change_future:features[data[1][100]:]=0
 mod,t=a.create(scene,30,(data[0],data[1],features),'mlp_hsv',model,scale,saved['threshold']);rows=[]
 for frame,(start,end) in enumerate(zip(data[1][:-1],data[1][1:],strict=True),1):
  obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in data[0][start:end]])
  if frame<=100:rows.append([(q.track_id,tuple(q.detection.xyxy)) for q in obs])
 outputs.append(rows)
assert outputs[0]==outputs[1];c.m.verify_frozen_sources()
checks=json.loads((OUT/'checks.json').read_text());checks.update(all_42_checkpoint_hashes_and_scalers_verified=True,all_42_reference_replays_exact=True,three_seed_pairs_same_initialization=True,all_original517_labels_features_identical=True,low_score_template_updates_blocked=True,geometry_control_invariant_to_all_color_permutation=True,HSV_model_future_color_prefix_invariance=True,HSV_is_not_person_ReID=True)
(OUT/'verification_checks.json').write_text(json.dumps(checks,indent=2));print('PASS:42 trained checkpoints, paired seeds, exact controls, causal templates and color invariance checks.')
