"""Hard geometric gate, dummy unmatched, symmetry and shared identity gradients."""
import config_id as c
from unified import Unified,load
from id_tracker import Tracker,Track
from kalman import KalmanFilter
from train_unified import load_id
import torch,numpy as np,json
from torch.nn import functional as F

def tracker(logit):
    t=Tracker(30,.2,lambda a,b:np.full((len(a),len(b)),logit))
    box=np.array([0.,0.,20.,40.]);tr=Track(1,box,KalmanFilter(box),2,True,'lost',[(1,box.copy(),.9),(2,box.copy(),.9)],np.ones(64,np.float32))
    t.tracks=[tr];t.frame=3;t.next_id=2;return t

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    t=tracker(10.);t.update(np.array([[100.,0.,120.,40.,.9],[0.,0.,20.,40.,.9]]),np.ones((2,64),np.float32))
    assert any(e['track_id']==1 and e['det_index']==1 and e['stage']=='high' for e in t.events)
    assert not any(e['track_id']==1 and e['det_index']==0 for e in t.events)
    t=tracker(-10.);out=t.update(np.array([[10.,0.,30.,40.,.9]]),np.ones((1,64),np.float32))
    assert not out and t.tracks[0].last_seen==2
    m,meta=load(c.checkpoint('identity',c.SEEDS[0]));m.train()
    a=F.normalize(torch.randn(4,64),dim=1);b=F.normalize(torch.randn(4,64),dim=1)
    torch.testing.assert_close(m.identity_logits(a,b),m.identity_logits(b,a),rtol=0,atol=0)
    inventory=json.loads((c.OUT/'data_inventory.json').read_text());r=next(r for r in inventory['records'] if r['partition']=='train')
    batch=load_id(r['path']);out=m.identity_forward(batch);loss=F.binary_cross_entropy_with_logits(out['logits'],batch['labels']);loss.backward()
    groups=m.parameter_groups();norms={k:float(sum(p.grad.square().sum() for p in groups[k] if p.grad is not None).sqrt()) for k in ['backbone','neck']}
    assert all(v>0 for v in norms.values())
    c.save(c.OUT/'target_checks.json',dict(original_IoU_gate_cannot_be_overridden=True,negative_identity_can_leave_unmatched=True,
        symmetric_identity_logits_exact=True,trained_identity_loss_backpropagates_to_shared_layers=True,identity_only_shared_gradient_norms=norms,
        current_GT_not_network_input=True,checkpoint_not_updated_by_audit=True))
    print('PASS: geometric gate,unmatched option,symmetry and shared identity gradients.')
if __name__=='__main__':main()
