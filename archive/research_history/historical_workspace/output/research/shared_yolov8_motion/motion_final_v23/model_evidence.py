from pathlib import Path
import sys,json,csv,inspect
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'association_training_v18'))
import assoc_config as q
import contexts,runtime
from id_tracker import Tracker
import torch
from torch.nn import functional as F

def main():
    torch.set_num_threads(1);plan=json.loads((OUT/'plan.json').read_text());checkpoint=Path(plan['checkpoint']['path']);assert q.digest(checkpoint)==plan['checkpoint']['sha256'];model,_=q.source.load(checkpoint);model.eval();batch=q.source.D.load(q.source.D.records('train')[0]['path']);state={k:v.detach().clone() for k,v in model.state_dict().items()};out=model(batch);effective=.25*out['delta'];motion=F.smooth_l1_loss(effective,batch['target'],beta=.1)+.01*effective.square().mean();motion.backward()
    def grad(pp):return float(torch.stack([p.grad.square().sum() for p in pp if p.grad is not None]).sum().sqrt()) if any(p.grad is not None for p in pp) else 0.
    gradients={k:grad(v) for k,v in model.parameter_groups().items()};assert gradients['backbone']>0 and gradients['neck']>0 and gradients['motion_head']>0 and gradients['detection_head']==0
    assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    with torch.no_grad():
        changed=model(dict(batch,target=torch.zeros_like(batch['target'])));assert torch.equal(out['delta'],changed['delta'])
    params=sum(p.numel() for p in model.head_parameters());assert params==16034
    sources={}
    for name,func in [('compact_head',model.from_visual),('spatial_sampling',model.visual_features),('motion_forward',model.forward),('motion_loss',model.residual_loss),('runtime',runtime.correction_centers),('context',contexts.describe),('tracker',Tracker.update)]:
        file=Path(inspect.getsourcefile(func));sources[name]=dict(path=str(file),line=inspect.getsourcelines(func)[1],sha256=q.digest(file))
    summaries=[]
    for seed in q.SEEDS:
        path=q.path('A_effective',seed);summary=json.loads((path.parent/'summary.json').read_text());assert q.digest(path)==summary['checkpoint_sha256'];summaries.append(summary)
    spec=dict(model='Existing shared YOLOv8n + own compact residual Motion MLP',head_parameters=params,visual_features=192,context_features=contexts.s.NAMES,input_features=210,architecture='LayerNorm192 visual + standardized/clamped18 context -> Linear210,64 -> ReLU -> Linear64,32 -> ReLU -> Linear32,2 -> 0.25tanh',raw_delta_bound=.25,inference_alpha=.25,effective_normalized_bound=.0625,
        training='3epochs720updates per seed;240trainpairs2455motiontargets,56validationpairs206targets;train320 inference640;warm previously fine-tuned V2joint epoch6 detector,not from scratch',train_scenes=['04','05','11'],validation_scenes=['09','13'],evaluation_scenes=['02','10'],sources=sources,training_summaries=summaries,motion_only_gradient_test=gradients,
        tests=dict(model_state_unchanged_by_gradient_audit=True,current_target_changes_do_not_change_forward_delta=True,motion_only_reaches_backbone_neck_MLP_not_Detect=True,head_parameter_count_verified=True,all3_checkpoint_hashes_verified=True),limitations=['Training gaps1/2/4/8 are simulated missing observations,not natural occlusions','Input is shared visual features+18 KF/history context,not literal five-centre sequence','MLP shifts association centre only;KF state/covariance not neurally updated','Different trained models have different detector weights;main ON/OFF compare within each checkpoint','All scenes previously examined;development only'])
    q.save(OUT/'model_evidence.json',spec);print('MODEL EQUATION/GRADIENT EVIDENCE PASS',params,gradients)
if __name__=='__main__':main()
