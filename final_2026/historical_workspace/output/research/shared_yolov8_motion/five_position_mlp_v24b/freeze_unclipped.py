import settings_unclipped as s
from network_unclipped import load
from train_unclipped import data
import json,torch,collections

def cv_predictions(x):
    q=x[:,:10].reshape(-1,5,2);t=x[:,10:15];tc=t-t.mean(1,keepdim=True);slope=(tc[:,:,None]*(q-q.mean(1,keepdim=True))).sum(1)/tc.square().sum(1)[:,None];return q.mean(1)-slope*t.mean(1)[:,None]+slope*x[:,15,None]
def main():
    torch.set_num_threads(1);entries=[]
    for seed in s.SEEDS:
        p=s.OUT/'models'/f's{seed}'/'best.pt';r=json.loads(p.with_name('summary.json').read_text());assert s.digest(p)==r['checkpoint_sha256'];entries.append(dict(seed=seed,path=str(p),sha256=s.digest(p),best_epoch=r['best_epoch'],epochs_run=r['epochs_run']))
    file=s.OUT/'models_frozen.json'
    if file.exists():assert json.loads(file.read_text())==entries
    else:s.save(file,entries)
    x,y,kf,meta=data('validation');preds={'KF':kf,'CV5':cv_predictions(x)}
    for e in entries:
        m,_=load(e['path']);m.eval().requires_grad_(False)
        with torch.no_grad():preds[f'MLP_s{e["seed"]}']=m(x)
    rows=[]
    for name,p in preds.items():
        masks=[('ALL',torch.ones(len(x),dtype=torch.bool))]+[(f'gap{g}',meta[:,4]==g) for g in s.GAPS]+[('visibility<0.3',meta[:,5]<.3),('visibility>=0.3',meta[:,5]>=.3)]
        for label,mask in masks:
            if not mask.any():continue
            d=p[mask]-y[mask];rows.append(dict(predictor=name,subset=label,n=int(mask.sum()),SmoothL1=float(torch.nn.functional.smooth_l1_loss(p[mask],y[mask],beta=.1)),endpoint_RMSE=float(d.square().sum(1).mean().sqrt()),coordinate_MAE=float(d.abs().mean())))
    s.write(s.OUT/'prediction_metrics.csv',rows);print('MODELS FROZEN',entries);print([r for r in rows if r['subset']=='ALL'])
if __name__=='__main__':main()
