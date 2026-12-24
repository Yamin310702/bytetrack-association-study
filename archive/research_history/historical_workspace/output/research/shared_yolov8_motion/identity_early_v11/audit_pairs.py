"""Unchanged validation identity pairs:loss vs ranking/calibration diagnostics."""
import config_early as c
from train_early import load_id
import torch,json,numpy as np
from torch.nn import functional as F

def auc(y,s):
    order=np.argsort(-s,kind='stable');z=y[order];scores=s[order];ends=np.r_[np.flatnonzero(np.diff(scores)!=0),len(scores)-1]
    tp=np.r_[0,np.cumsum(z)[ends]]/y.sum();fp=np.r_[0,np.cumsum(1-z)[ends]]/(1-y).sum()
    return float(np.sum((tp[1:]+tp[:-1])*.5*np.diff(fp)))

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    inv=json.loads((c.OUT/'data_inventory.json').read_text());records=[r for r in inv['records'] if r['partition']=='validation'];rows=[]
    for arm in ['fixed2']+c.ARMS:
        for seed in c.SEEDS:
            path=c.previous.checkpoint('identity',seed) if arm=='fixed2' else c.checkpoint(arm,seed)
            m,_=c.load(path);m.eval().requires_grad_(False);logits=[];labels=[]
            with torch.no_grad():
                for r in records:
                    b=load_id(r['path']);logits.extend(m.identity_forward(b)['logits'].tolist());labels.extend(b['labels'].tolist())
            logits=np.array(logits);y=np.array(labels);prob=1/(1+np.exp(-logits));pred=prob>=.5
            tp=int((pred&(y==1)).sum());fp=int((pred&(y==0)).sum());fn=int((~pred&(y==1)).sum())
            loss=float(F.binary_cross_entropy_with_logits(torch.tensor(logits),torch.tensor(y)))
            if arm!='fixed2':
                expected=json.loads((c.folder(arm,seed)/'summary.json').read_text())['best_BCE'];assert abs(loss-expected)<2e-6
            rows.append(dict(arm=arm,seed=seed,pairs=len(y),unweighted_BCE=loss,ROC_AUC=auc(y,logits),accuracy_at0_5=float(np.mean(pred==y)),
                F1_at0_5=2*tp/max(2*tp+fp+fn,1),TP=tp,FP=fp,FN=fn,mean_same_score=float(prob[y==1].mean()),mean_different_score=float(prob[y==0].mean()),
                probability_calibration_claim=False))
    c.write(c.OUT/'validation_pair_audit.csv',rows)
    print('PASS: selected BCE reproduced;pair ROC/AUC/F1/calibration diagnostics saved,not used to reselect.')
if __name__=='__main__':main()
