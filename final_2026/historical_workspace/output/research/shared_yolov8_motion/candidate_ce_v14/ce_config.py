from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;V12=HERE.parent/'resolution_v12';sys.path.insert(0,str(V12))
import config_res as c
import infer_res as old
sys.path.insert(0,str(HERE))
OUT=HERE/'results';save,write,digest=c.save,c.write,c.digest
SEEDS=[20261201,20261202,20261203];ARMS=['BCE','CE'];SOURCE=c.source.V10/'id_tracker.py'
def freeze():
    plan=dict(task='Frozen shared detector/motion/identity features + new candidate/no-match MLP; BCE vs listwise CE, same data/budget/architecture.',
        checkpoint=json.loads((c.OUT/'recommended_tracking.json').read_text())['checkpoint'],seeds=SEEDS,arms=ARMS,input=640,gamma=.2,
        data='Actual baseline stage queries;train04/05/11 first-half,validation09/13 first-half. Known consistent2observationGTsource,all candidate GT owners uniquely known. Unknown groups excluded. GT only offline labelling,never inference.',
        features='Pair136:absdiff64,product64,IoU,score,dx/w,dy/h,logwidthratio,logheightratio,elapsed/8,stage/3;query8:maxIoU,secondIoU,maxscore,log1pN,elapsed/8,lastscore,log1phistory,stage/3.',
        architecture='Pair LayerNorm136 Linear136x32 ReLU Linear32x1;no-match LayerNorm8 Linear8x16 ReLU Linear16x1. Residual pair logit4IoU+0.2tanh(oldidentitylogit) +learned;no-match learned. Last layers initialized zero.',
        loss='CE=-logsumexp(logsoftmax over candidates+NoMatch at valid target slots);multiple same-GT boxes accepted as target set. BCE=mean binaryCE over same candidate/no-match logits and target multi-hot. No-match positive only fully-known all-negative query.',
        training='Only new heads train;cached shared features fixed;AdamW lr.001 wd.0001,clip5,batch32queries,max30epochs,patience5,min_delta.0001. Full pool per epoch;3seeds pairedinit/order. Each arm early stops by validation categorical CE;epoch0 fallback included.',
        inference='Original detection/IoU gates/KF/motion1/lifecycle/thresholds fixed at V12 baseline(.3high,.5low,gap1). Neural applies confirmed >=2obs elapsed1..8. Cost=noMatchLogit-candidateLogit with own Hungarian private unmatched columns;no bias sweep,margin0. Other rows retain original score/cardinality cost.',
        selection='Epoch validation CE only,freeze all checkpoints before tracking. Tracking validation636frames diagnostic;no tracking epoch/bias/seed choice. Evaluate baseline +both objectives all3seeds on625frames,not best test seed.',
        limitations='Development scenes already inspected;self-supervision GT labels sparse,baseline-rollout distribution shift. Feature-only matching experiment;shared YOLO frozen,not end-to-end retraining. No guarantee CE or low entropy reduces Frag.',
        source_sha256=digest(SOURCE))
    p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:save(p,plan)
    layout=json.loads((c.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
    return plan
