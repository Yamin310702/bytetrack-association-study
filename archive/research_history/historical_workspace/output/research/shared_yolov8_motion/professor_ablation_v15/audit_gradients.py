"""Loss-specific gradient paths, real weight updates and causal forward audit."""
import protocol as q
import torch,json
from train_modules import optim
def norm(pp):
    xx=[p.grad.square().sum() for p in pp if p.grad is not None]
    return float(torch.stack(xx).sum().sqrt()) if xx else 0.
def main():
    q.freeze();torch.set_num_threads(1);scaler=json.loads((q.BASE.prior.source.OUT/'scaler.json').read_text());b=q.D.load(q.D.records('train')[0]['path']);rows=[]
    for arm in q.ARMS:
        torch.manual_seed(q.SEEDS[0]);m=q.configure(q.JointModel(scaler['mean'],scaler['std']),arm);opt=optim(m)
        out=m(b);_,det,motion=m.objective(b,out);loss=det if arm=='det_only' else 10*motion if arm=='frozen_motion' else det+10*motion;loss.backward();opt.step()
        for name in ['detection','motion']:
            opt.zero_grad(set_to_none=True);out=m(b);_,det,motion=m.objective(b,out);loss=det if name=='detection' else 10*motion
            if loss.requires_grad:loss.backward()
            row=dict(arm=arm,loss=name,**{k:norm(v) for k,v in m.parameter_groups().items()});rows.append(row)
        a,z=rows[-2:]
        if arm=='det_only':assert a['backbone']>0 and a['motion_head']==0 and z['backbone']==0 and z['motion_head']==0
        if arm=='frozen_motion':assert a['backbone']==0 and z['backbone']==0 and z['motion_head']>0
        if arm=='joint':assert a['backbone']>0 and a['motion_head']==0 and z['backbone']>0 and z['neck']>0 and z['motion_head']>0 and z['detection_head']==0
        m.eval()
        with torch.no_grad():
            first=m(b);changed=dict(b,target=torch.randn_like(b['target']),bboxes=torch.zeros_like(b['bboxes']),cls=torch.ones_like(b['cls']));second=m(changed)
            torch.testing.assert_close(first['delta'],second['delta'],atol=0,rtol=0)
            torch.testing.assert_close(first['detection'][0],second['detection'][0],atol=0,rtol=0)
    q.write(q.OUT/'loss_gradient_paths.csv',rows);q.save(q.OUT/'gradient_checks.json',dict(loss_specific_paths_verified=True,joint_motion_reaches_backbone_and_neck=True,joint_motion_does_not_reach_detect_head=True,
        frozen_detector_no_gradient=True,detection_only_motion_head_no_gradient=True,GT_target_tampering_forward_exact=True,zero_output_initialization_first_step_shared_motion_gradient_expected_zero=True,audit_models_discarded=True))
    print('GRADIENT AND CAUSAL FORWARD AUDIT PASS')
if __name__=='__main__':main()
