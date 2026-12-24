from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'association_training_v18'))
import assoc_config as previous
q=previous;SEEDS=q.SEEDS;ALPHAS=[0.,.25];RULES=['original','postclip'];save,write,digest=q.save,q.write,q.digest

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(task='Path step1:full complete-window post-clipping NMS control; no new network training',seeds=SEEDS,checkpoint_arm='A_effective',checkpoints={str(s):dict(path=str(q.path('A_effective',s)),sha256=digest(q.path('A_effective',s))) for s in SEEDS},rules=RULES,postclip_NMS_IoU=.7,postclip='Deterministic score descending,original index on ties;suppress IoU>0.7;restore retained original ordering;no score/threshold sweep',alphas=ALPHAS,size=640,
        tracking='Same own KF/Hungarian/high.6 low.1 highIoU.3 lowIoU.5 gap1 lifecycle;independent tracker/history for each alpha and preprocessing. Motion centres recomputed on each changed track history;shared CNN frame features only.',
        controls='Original tracking/detections reuse exact V18 A archives read-only. Fresh original decoded detections/AP must byte-match archive. Fresh original alpha.25 full replay must match all outputs.',
        validation='All3seeds complete636frames09/13. Main comparison alpha.25;alpha0 diagnostic. Freeze recommendation before evaluation.',
        adopt_rule='Adopt postclip only if mean3seed matched-alpha HOTA and IDF1 nondecrease,FP/FN/IDSW/Frag nonincrease,and at least one strictly improves;otherwise retainoriginal. All six metrics considered;no test reselection.',
        evaluation='Both predeclared rules all3seeds,OFF/ON,complete625frames02/10 after validation choice frozen;report all controls without reselecting by evaluation.',
        scope='Full predefined sequence windows,not entire original5316frames. Previously seen development scenes;no independent generalization/significance claim. Step1 preprocessing control,not new backprop model.',
        path=['1 postclip full-window control','2 train shared-feature identity head','3 train no-match and integrate unmatched-aware assignment','4 train duplicate-birth head'])
    p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:save(p,plan)
    layout=json.loads((q.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
    for phase in ['validation','evaluation']:
        root=OUT/'arms/original/tracking'/phase;root.mkdir(parents=True,exist_ok=True);source=q.OUT/'arms/A_effective/tracking'/phase
        for sub in ['detections','detection_eval','MOT17']:
            if not(root/sub).exists():(root/sub).symlink_to(source/sub,target_is_directory=True)
    return plan
if __name__=='__main__':freeze();print('V22 PLAN FROZEN')
