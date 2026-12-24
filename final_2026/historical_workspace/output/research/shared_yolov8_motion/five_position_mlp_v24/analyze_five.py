from pathlib import Path
import sys,json,csv,statistics
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OTHER=HERE.parent/'five_position_mlp_v24b';sys.path.insert(0,str(OTHER))
from network_five import load as load_clipped
from network_unclipped import load as load_unclipped
from train_five import data
from freeze_five import cv_predictions
import torch

def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
    with p.open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    torch.set_num_threads(1);tracking=[];training=[];fit=[]
    for policy,root,loader in [('clipped',HERE,load_clipped),('unclipped',OTHER,load_unclipped)]:
        for phase in ['validation','evaluation']:
            for r in read(root/'results'/f'{phase}_means.csv'):
                if policy=='unclipped' and r['predictor'] in ['KF','CV5']:continue
                tracking.append(dict(phase=phase,input_policy=policy if r['predictor'] in ['MLP','BLEND'] else 'not_applicable',**r))
        for seed in [20261201,20261202,20261203]:
            summary=json.loads((root/'results/models'/f's{seed}'/'summary.json').read_text());training.append(dict(input_policy=policy,seed=seed,parameters=summary['parameters'],best_epoch=summary['best_epoch'],epochs_run=summary['epochs_run'],updates_executed=summary['optimizer_updates_executed'],selected_checkpoint_updates=summary['selected_checkpoint_updates'],best_validation_loss=summary['best_validation']['loss'],best_validation_RMSE=summary['best_validation']['RMSE']))
    for phase in ['train','validation']:
        x,y,kf,meta=data(phase);preds={'KF':[kf],'CV5':[cv_predictions(x)]}
        for policy,root,loader in [('clipped',HERE,load_clipped),('unclipped',OTHER,load_unclipped)]:
            pp=[]
            for seed in [20261201,20261202,20261203]:
                m,_=loader(root/'results/models'/f's{seed}'/'best.pt');m.eval().requires_grad_(False)
                with torch.no_grad():pp.append(m(x))
            preds['MLP_'+policy]=pp
        for name,pp in preds.items():
            errors=[float((p-y).square().sum(1).mean().sqrt()) for p in pp];losses=[float(torch.nn.functional.smooth_l1_loss(p,y,beta=.1)) for p in pp];fit.append(dict(partition=phase,predictor=name,examples=len(x),models=len(pp),endpoint_RMSE=statistics.mean(errors),endpoint_RMSE_seed_SD=statistics.stdev(errors) if len(pp)>1 else 0.,SmoothL1=statistics.mean(losses)))
    write(OUT/'all_tracking_comparisons.csv',tracking);write(OUT/'all_training_models.csv',training);write(OUT/'fit_generalization.csv',fit);print('SIX-MODEL COMPARISON COMPLETE')
if __name__=='__main__':main()
