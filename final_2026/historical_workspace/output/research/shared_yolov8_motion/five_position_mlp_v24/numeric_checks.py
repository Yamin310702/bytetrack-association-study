"""Independent NumPy2 validation of training-only scaling and feature semantics."""
from pathlib import Path
import numpy as np,json,hashlib
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    inventory=json.loads((OUT/'data_inventory.json').read_text());plan=json.loads((OUT/'plan.json').read_text());train=[];totals={};checks=[]
    for row in inventory:
        p=OUT/row['path'];assert digest(p)==row['sha256'];z=np.load(p);x=z['x'];y=z['y'];meta=z['meta'];assert x.shape==(row['examples'],16) and y.shape==(row['examples'],2);assert np.isfinite(x).all() and np.isfinite(y).all();assert np.array_equal(x[:,8:10],np.zeros_like(x[:,8:10]));assert np.array_equal(x[:,14],np.zeros_like(x[:,14]));assert (np.diff(x[:,10:15],axis=1)>0).all();assert (meta[:,1]>meta[:,0]).all() and np.array_equal(meta[:,1]-meta[:,0],meta[:,4]);info=(plan['training_scene_windows'] if row['phase']=='train' else plan['validation_windows'])[row['scene']];assert np.allclose(x[:,15],meta[:,4]/info['fps'],atol=1e-7);assert meta[:,1].max()<=info['validation_frames'];totals[row['phase']]=totals.get(row['phase'],0)+len(x)
        if row['phase']=='train':train.append(x)
        checks.append(dict(scene=row['scene'],phase=row['phase'],examples=len(x),all_semantics_verified=True))
    train=np.concatenate(train).astype(np.float64);mean=train.mean(0);std=train.std(0);std=np.where(std<1e-6,1.,std);scaler=json.loads((OUT/'scaler.json').read_text());assert np.allclose(mean.astype(np.float32),scaler['mean'],rtol=1e-6,atol=1e-7);assert np.allclose(std.astype(np.float32),scaler['std'],rtol=1e-6,atol=1e-7);assert set(plan['training_scene_windows']).isdisjoint(plan['validation_windows']);assert set(plan['training_scene_windows']).isdisjoint(plan['evaluation_windows']);assert set(plan['validation_windows']).isdisjoint(plan['evaluation_windows']);(OUT/'numeric_checks.json').write_text(json.dumps(dict(totals=totals,files=checks,independent_numpy2_train_only_scaler_exact=True,source_feature_time_horizon_semantics_verified=True,scenes_disjoint=True),indent=2));print('NUMERIC DATA/SCALER CHECKS PASS',totals)
if __name__=='__main__':main()
