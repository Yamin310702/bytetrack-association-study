from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;V17=HERE.parent/'alpha_training_v17';sys.path.insert(0,str(V17))
import alpha_config as previous
sys.path.insert(0,str(HERE))
import torch,numpy as np
source=previous.source;OUT=HERE/'results';SEEDS=source.SEEDS;ARMS=['A_effective','B_raw','C_association'];ALPHA=.25;EPOCHS=3;ASSOC_WEIGHT=.1
save,write,digest=source.save,source.write,source.digest
def path(arm,seed):return previous.path(ALPHA,seed) if arm=='A_effective' else OUT/'models'/f'{arm}_s{seed}'/'final.pt'
def freeze():
    plan=dict(task='Professor shared YOLO+MotionMLP A/B/C backpropagation ablation:effective penalty vs raw penalty vs added differentiable association.',
        arms=ARMS,seeds=SEEDS,alpha=ALPHA,epochs=EPOCHS,updates=720,
        initialization='Same V15 warm V2joint epoch6 detector+new zero-output16034param motion head. Fresh identical per-seed initialization/order,not continuation from trained A.',
        reference='Reuse3 existing V17alpha.25 epoch3 A checkpoints;three-step A loss/state parity againstV17 code required.6new B/C models.',
        objectives={'A_effective':'Ldet+10*(SmoothL1(alpha*r,target)+.01mean((alpha*r)^2))','B_raw':'Ldet+10*(SmoothL1(alpha*r,target)+.01mean(r^2))','C_association':'B +0.1*Lassociation'},
        association='Fixed warm-detector actual current-image boxes on SAME V3pair images;strict unique valid GT owners;source previousbox owner must match cachedGTid. Unknown sources/candidates excluded. No evaluation GT used in training.',
        groups='Separate high>=.6 and low.1..6 stages;low onlyelapsed1/2. GT-free local pool IoU>=.1 OR normalizedcentreDistance^2<=2.25;top8byKF IoU. Requireknownpositive and (knownnegative OR >=2same-person boxes).',
        targets='Wrong-person candidates target0;correct-person boxes share soft target proportional softmax(GTboxIoU/0.1). Same-person alternatives are not labelled as different people. No-match/no-positive groups omitted fromassociation loss.',
        scores='Differentiable s=5*IoU(predicted associationbox,detached candidate)-normalized centreDistance^2. Pred centre=KFcentre+alpha*r*sourceWH;held sourceWH for elapsed>1,otherwise KFWH. CE soft target. No differentiatingNMS/Hungarian/hard gates.',
        gradients='Association score differentiates through motion correction into MotionMLP and shared backbone/neck;frozen candidate boxes/labels. No new candidate-classifier head,not V14 frozen-feature classifier.',
        budget='Same240trainpairs2455motiontargets,56valpairs206targets,simulatedgaps. A/B/Csameimages/orders720updates. C adds supervision,not extraimageupdates. Detector1e-5/head1e-4 AdamW wd1e-4 clip10;BNstats/DFL fixed. No LR/lambda/epoch sweep.',
        resolutions='Train320/infer640 allarms,unchanged. Alpha fixed.25 in loss+matched inference;OFF0 diagnostic samecheckpoint.',
        selection='Fixed epoch3 all arms. Freezeall9checkpointsbeforefullvalidation. Recommend ONE arm by matched-alpha mean3seed validationHOTA,IDF1,fewerIDs,preferA tie. Then freeze recommendation.',
        evaluation='All3predeterminedarms,all3seeds,OFF/matched,full625frames02/10;no evaluation arm/seed/threshold reselection. Allcomparisons reported,not a best-test-model search.',
        limitations='Previouslyseen developmentscenes;fixed warmcandidate pool vs evolving inference pools;local stage scores not full differentiable globalassignment;centre-only head cannot resolve all identity/size ambiguity. Conservative unknown exclusion removes difficult crowded cases. No guaranteed improvement.',
        base_inventory_sha256=digest(source.BASE.prior.source.OUT/'data_inventory.json'),scaler_sha256=digest(source.BASE.prior.source.OUT/'scaler.json'),
        warm_checkpoint=dict(path=str(source.BASE.WARM),sha256=digest(source.BASE.WARM)),A_sha256={str(s):digest(path('A_effective',s)) for s in SEEDS})
    file=OUT/'plan.json'
    if file.exists():assert json.loads(file.read_text())==plan
    else:save(file,plan)
    layout=json.loads((source.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout);return plan
