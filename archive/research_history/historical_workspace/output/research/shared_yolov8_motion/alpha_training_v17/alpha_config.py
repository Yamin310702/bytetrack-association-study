"""Alpha is inside training loss AND matched inference, not posthoc scaling only."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;V15=HERE.parent/'professor_ablation_v15';sys.path.insert(0,str(V15))
import protocol as source
assert Path(source.__file__).resolve()==V15/'protocol.py'
sys.path.insert(0,str(HERE))
import torch,numpy as np
OUT=HERE/'results';ALPHAS=[.25,.5,1.];SEEDS=source.SEEDS;EPOCHS=3
save,write,digest=source.save,source.write,source.digest
def arm(alpha):return f'a{round(alpha*100):03d}'
def path(alpha,seed):return source.path('joint',seed) if alpha==1 else OUT/'models'/f'{arm(alpha)}_s{seed}'/'final.pt'
def objective(model,batch,out,alpha):
    # Alpha=1 dispatch preserves the archived V15 objective exactly.
    return model.objective(batch,out if alpha==1 else dict(out,delta=alpha*out['delta']))
def freeze():
    old=json.loads((source.OUT/'plan.json').read_text());plan=dict(task='Joint detection+motion backpropagation with effective correction alpha*raw_delta in training loss and inference.',
        alphas=ALPHAS,seeds=SEEDS,epochs=EPOCHS,updates_per_model=720,initialization=old['initialization'],warm_checkpoint=old['warm_checkpoint'],
        inventory_sha256=old['inventory_sha256'],scaler_sha256=old['scaler_sha256'],training_input=320,tracking_input=640,
        loss='Ldet+10*(SmoothL1_beta.1(alpha*raw_delta,target)+.01mean((alpha*raw_delta)^2));raw_delta=.25tanh(MLP). No additional raw-output regularizer.',
        training='Fresh same V15 warm detector+zero head per seed/alpha;same initialization,batch order,AdamW detector1e-5/head1e-4 wd1e-4 clip10,3epochs720updates. Same LR means alpha alters effective gradient/capacity;not a pure inference attenuation experiment.',
        reference='Reuse all3 exact V15 alpha1 joint epoch3 checkpoints;three-step alpha1 training parity check required. No continuation from alpha1 trained weights for smaller alphas.',
        tracking='Fixed own V15 IoU/KF/Hungarian/gap1,lifecycle,thresholds;no identity/CE extensions. Each checkpoint alpha0 OFF and matched training alpha at inference. Scale exactly once.',
        validation='Full636frames09/13:all3trainingalphas x3seeds x2inference modes. Choose ONE global training alpha by mean matched-alpha HOTA,then meanIDF1,fewermeanIDSW,prefer1tie. No best-seed selection.',
        evaluation='After global alpha+checkpoint hashes frozen:only alpha1 reference and validation-selected alpha,each3seeds OFF/matched,full625frames02/10. No test-alpha or epoch selection.',
        bound='Effective output bounded to +/-0.25alpha of source box size. Alpha0 not trained:motion gradient zero. Smaller alpha can be offset by learned raw output within tanh bound.',
        data=old['data'],splits=old['split'],scope='All scenes previously seen;development-only,not pristine generalization or guaranteed improvement. Current GT targets only,no onlineGT.',
        source_sha256={str(p.relative_to(HERE.parent)):digest(p) for p in [V15/'protocol.py',V15/'train_modules.py',HERE.parent/'joint_v7/network.py',HERE.parent/'residual_v3/residual_model.py',HERE.parent/'residual_v3/runtime.py']},
        reference_sha256={str(s):digest(path(1.,s)) for s in SEEDS})
    target=OUT/'plan.json'
    if target.exists():assert json.loads(target.read_text())==plan
    else:save(target,plan)
    layout=json.loads((source.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout);return plan
