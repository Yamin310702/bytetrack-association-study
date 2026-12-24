import settings_five as s
from train_five import data
from network_five import load
from freeze_five import cv_predictions
import torch

def main():
    torch.set_num_threads(1);model,_=load(s.OUT/'models/s20261201/best.pt');rows=[]
    for phase in ['train','validation']:
        x,y,kf,meta=data(phase)
        with torch.no_grad():
            z=(x-model.mean)/model.std;mask=(z.abs()>10).any(1);pred=model(x);cv=cv_predictions(x)
            for label,keep in [('ALL',torch.ones(len(x),dtype=torch.bool)),('clipped',mask),('not_clipped',~mask)]:
                if keep.any():rows.append(dict(phase=phase,subset=label,n=int(keep.sum()),MLP_RMSE=float((pred[keep]-y[keep]).square().sum(1).mean().sqrt()),CV5_RMSE=float((cv[keep]-y[keep]).square().sum(1).mean().sqrt()),KF_RMSE=float((kf[keep]-y[keep]).square().sum(1).mean().sqrt())))
    s.save(s.OUT/'input_domain_diagnostic.json',rows)
if __name__=='__main__':main()
