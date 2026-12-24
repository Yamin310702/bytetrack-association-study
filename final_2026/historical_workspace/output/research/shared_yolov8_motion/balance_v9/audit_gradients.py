"""Train-only fixed-batch gradient diagnostic; no checkpoint updates."""
import config_balance as c
import torch,json

def main():
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    b=c.D.load(c.D.records('train')[0]['path']);rows=[]
    for w in c.WEIGHTS:
        m,_=c.load(c.checkpoint(c.SEEDS[0],w));m.train();ps=list(m.parameter_groups()['backbone'])+list(m.parameter_groups()['neck'])
        vectors={}
        for kind in ['detection','motion']:
            m.zero_grad(set_to_none=True);out=m(b);_,det,motion=m.objective(b,out)
            loss=det if kind=='detection' else w*motion;loss.backward()
            vectors[kind]=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in ps]).detach().clone()
        a,d=vectors['detection'],vectors['motion'];na=float(a.norm());nd=float(d.norm());cos=float(a@d/(a.norm()*d.norm())) if na*nd else None
        rows.append(dict(seed=c.SEEDS[0],weight=w,train_batch=c.D.records('train')[0]['path'],detection_shared_grad_norm=na,
            weighted_motion_shared_grad_norm=nd,motion_to_detection_norm_ratio=nd/max(na,1e-12),shared_gradient_cosine=cos))
    # At fixed weights, lambda scales only the motion derivative w.r.t.delta.
    m,_=c.load(c.checkpoint(c.SEEDS[0],10));m.train();out=m(b);_,det,motion=m.objective(b,out)
    gm=torch.autograd.grad(motion,out['delta'],retain_graph=True)[0]
    for w in c.WEIGHTS:
        g=torch.autograd.grad(det+w*motion,out['delta'],retain_graph=True)[0]
        torch.testing.assert_close(g,w*gm)
    c.write(c.OUT/'gradient_diagnostics.csv',rows)
    c.save(c.OUT/'gradient_checks.json',dict(lambda_scales_motion_derivative_at_fixed_weights=True,checkpoint_weights_not_updated=True,
        diagnostic_only_first_seed_one_training_batch=True,norms_before_global_clipping=True,not_an_all_data_conflict_claim=True))
    print('PASS: lambda derivative scaling; train-only shared-gradient diagnostics saved.')
if __name__=='__main__':main()
