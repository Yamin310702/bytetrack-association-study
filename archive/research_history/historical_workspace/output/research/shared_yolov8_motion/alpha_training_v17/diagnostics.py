"""Output compensation and bound feasibility, before tracking results are known."""
import alpha_config as q
from train_alpha import validation
import torch,json,numpy as np
def main():
    torch.set_num_threads(1);frozen=json.loads((q.OUT/'training_frozen.json').read_text());rows=[];bounds=[]
    for e in frozen:
        alpha=e['alpha'];seed=e['seed'];m,_=q.source.load(q.path(alpha,seed));m.eval().requires_grad_(False);stats=validation(m,alpha)
        rows.append(dict(alpha=alpha,seed=seed,**stats));print('Motion diagnostics',alpha,seed,flush=True)
    q.write(q.OUT/'motion_diagnostics.csv',rows)
    for part in ['train','validation']:
        targets=[]
        for r in q.source.D.records(part):
            with np.load(q.source.BASE.prior.source.OUT/r['path']) as z:targets.append(z['target'].copy())
        target=np.concatenate(targets)
        for alpha in q.ALPHAS:
            limit=.25*alpha;outside=(np.abs(target)>limit).any(1);best_error=target-np.clip(target,-limit,limit)
            bounds.append(dict(partition=part,alpha=alpha,effective_bound=limit,targets=len(target),outside_bound=int(outside.sum()),outside_pct=float(100*outside.mean()),theoretical_normalized_RMSE_floor=float(np.sqrt(np.square(best_error).sum()/len(target)))))
    q.write(q.OUT/'effective_bound_audit.csv',bounds);print('ALPHA MOTION DIAGNOSTICS COMPLETE')
if __name__=='__main__':main()
