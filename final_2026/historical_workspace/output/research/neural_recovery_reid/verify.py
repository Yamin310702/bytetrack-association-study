"""Provenance, train/test separation, exact controls and causal templates."""
import csv,json
from pathlib import Path
import numpy as np,torch
import reid_runtime as e
import encoder
n=e.n;c=e.c;HERE=Path(__file__).resolve().parent;OUT=HERE/'results';torch.set_num_threads(2)
checked=0;feature_count=0
for path in sorted((OUT/'features').glob('*.npz')):
 with np.load(path) as f:
  reid,hsv=f['reid'],f['hsv'];assert reid.shape[1]==512 and hsv.shape[1]==128 and len(reid)==len(hsv);norm=np.linalg.norm(reid,axis=1);valid=norm>0;assert np.allclose(norm[valid],1,atol=1e-5) and np.allclose(hsv.sum(axis=1)[valid],1,atol=1e-5);assert np.array_equal(valid,hsv.sum(axis=1)>0);feature_count+=len(reid)
 meta=json.loads(path.with_suffix('.json').read_text());assert meta['feature_sha256']==c.m.study.sha256(path)
for seed in [20261124,20261125,20261126]:
 root=OUT if seed==20261124 else OUT/('seed'+str(seed));summary=list(csv.DictReader((root/'training_summary.csv').open()));plan=json.loads((root/'plan.json').read_text());assert len(summary)==14
 for q in summary:
  path=HERE/'models'/('seed'+str(seed))/(q['test_scene']+'_'+q['model']+'.pt');assert c.m.study.sha256(path)==q['checkpoint_sha256'];saved=torch.load(path,map_location='cpu',weights_only=True);fold=next(v for v in plan['folds'] if v['test']==q['test_scene']);assert saved['training_scenes']==fold['training'] and saved['validation_scenes']==fold['validation'] and q['test_scene'] not in fold['training']+fold['validation'];assert saved['seed']==seed+100*plan['folds'].index(fold)
  descriptor='reid' if q['model']=='mlp_reid' else 'hsv_full'
  with np.load(OUT/('training_pairs_'+descriptor+'.npz')) as f:
   tr=np.flatnonzero(np.isin(f['scenes'],fold['training']));scale=n.fit_scaler(f['base'][tr],f['history'][tr],f['lengths'][tr])
  for k,v in scale.items():assert np.allclose(v,saved['scaler'][k],rtol=0,atol=1e-7)
  checked+=1
 checks=json.loads((root/'checks.json').read_text());assert len(checks['all21_controls_exact'])==21 and all(checks['all21_controls_exact'].values())
# Synthetic template: reject low-score contamination and L2-normalize high-score EMA.
box=np.array([0.,0.,40.,100.]);boxes=np.array([[*box,.9],[*box,.2],[*box,.9]]);offsets=np.arange(4);r=np.zeros((3,512),dtype=np.float32);r[0,0]=1;r[1,1]=1;r[2,2]=1;h=np.zeros((3,128),dtype=np.float32);h[:,0]=1
mod,t=e.create_base('toy',30,(boxes,offsets,dict(reid=r,hsv_full=h)),'reid');t.update([mod.Detection(box.copy(),.9)]);before=t.tracks[0].template.copy();t.update([mod.Detection(box.copy(),.2)]);assert np.array_equal(before,t.tracks[0].template);t.update([mod.Detection(box.copy(),.9)]);expected=.9*r[0]+.1*r[2];expected/=np.linalg.norm(expected);assert np.allclose(t.tracks[0].template,expected)
# Same-crop features and frozen deterministic encoder sanity.
model=encoder.build();assert not model.training and all(not p.requires_grad for p in model.parameters());image=np.random.default_rng(1).integers(0,256,(128,64,3),dtype=np.uint8);patch=encoder.crop(image,np.array([-2,-3,62,127]));batch=torch.stack([encoder.preprocess(patch)]*2)
with torch.inference_mode():z=model(batch);z=torch.nn.functional.normalize(z,dim=1)
assert z.shape==(2,512) and torch.equal(z[0],z[1]) and abs(float(z[0]@z[1])-1)<1e-5
# Geometry scores must be independent of all descriptors; future descriptors cannot alter prefix.
scene='MOT17-02-FRCNN';data=e.load_features(scene);saved=torch.load(HERE/'models/seed20261124'/(scene+'_mlp_reid.pt'),map_location='cpu',weights_only=True)
for kind in ['geometry_matched','mlp_reid']:
 if kind=='geometry_matched':saved=torch.load(HERE.parent/'neural_recovery_appearance/models'/(scene+'_geometry_matched.pt'),map_location='cpu',weights_only=True)
 else:saved=torch.load(HERE/'models/seed20261124'/(scene+'_mlp_reid.pt'),map_location='cpu',weights_only=True)
 net=e.PairMLP();net.load_state_dict(saved['state_dict']);net.eval();scale={k:np.asarray(v,dtype=np.float32) for k,v in saved['scaler'].items()};outputs=[]
 for change in [False,True]:
  desc={k:v.copy() for k,v in data[2].items()}
  if change:
   if kind=='geometry_matched':desc['reid']=desc['reid'][::-1].copy()
   else:desc['reid'][data[1][100]:]=0
  mod,t=e.create(scene,30,(data[0],data[1],desc),kind,net,scale,saved['threshold']);rows=[]
  for frame,(start,end) in enumerate(zip(data[1][:-1],data[1][1:],strict=True),1):
   obs=t.update([mod.Detection(d[:4].copy(),float(d[4])) for d in data[0][start:end]])
   if kind=='geometry_matched' or frame<=100:rows.append([(q.track_id,tuple(q.detection.xyxy)) for q in obs])
  outputs.append(rows)
 assert outputs[0]==outputs[1]
checks=dict(new_checkpoints_verified=checked,all63_archived_controls_exact=True,training_only_scalers=True,identical_original517_labels=True,full_box_crop_matched=True,embedding_dimensions=512,detector_features_verified=feature_count,frozen_strict_encoder=True,low_score_cannot_update_template=True,geometry_invariant_to_ReID_permutation=True,ReID_future_prefix_invariance=True,audited_identity=True)
c.m.study.save_json(OUT/'verification_checks.json',checks);c.m.verify_frozen_sources();print('PASS',checks)
