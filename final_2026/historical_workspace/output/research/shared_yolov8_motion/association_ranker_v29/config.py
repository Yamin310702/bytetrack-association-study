from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent/'five_position_mlp_v24';sys.path.insert(0,str(BASE))
import settings_five as previous
SEEDS=previous.SEEDS;DATA=previous.DATA;ROOT=previous.ROOT
save,write,digest,split,cache_path=previous.save,previous.write,previous.digest,previous.split,previous.cache_path
sys.path.insert(0,str(HERE))
np=previous.np;iou_matrix=previous.iou_matrix;ENCODER=ROOT/'neural_recovery_reid';ARMS=['IoU','Geometry','Appearance','Learned']
def freeze():
 OUT.mkdir(parents=True,exist_ok=True);old=json.loads((previous.OUT/'plan.json').read_text());plan=dict(task='Train candidate/no-match association MLP on actual fixed-detector KF rollout groups;frozen YOLO and OSNet;no motion MLP',seeds=SEEDS,arms=ARMS,frozen_detector=old['frozen_detector'],source_caches=old['source_caches'],training_windows=split('train'),validation_windows=split('validation'),evaluation_windows=split('evaluation'),encoder=dict(path=str(ENCODER/'weights/osnet_x0_25_msmt17.pth'),sha256=digest(ENCODER/'weights/osnet_x0_25_msmt17.pth'),source_sha256=digest(ENCODER/'vendor/osnet.py'),preprocess_sha256=digest(ENCODER/'encoder.py'),frozen=True),
 model='candidate residual18->32ReLU->16ReLU->1 plus no-match9->16ReLU->1;1330parameters;zero final layers;train-only scaler',
 gallery='EMA normalize(.9old+.1new),birth/high/confirmation only;low/recovery never update;all source frames strictly before query',
 labels='After GT-free IoU rollout;last2 observed source boxes unique marked-person GT owners must agree with latest high gallery observation owner;source GT exists current frame;known candidates labelledsame/different;unknown candidates masked;no-match rows only if every gate-eligible candidate has known owner and nonepositive',
 candidate_pool='Original high/low/recovery stage pools and original IoU gates unchanged;no extra recovery,low-score birth or below-gate edge',
 controls='IoU exact original ownKF;Geometry cost-limited log(IoU/min_gate) vsdummy0;Appearance cost-limited log(cosine/.8) for valid source/candidate descriptors,geometryfallback;Learned=Appearance+pair_residual-no_match_residual on descriptor-valid edges;allone-to-one,Hungarian,dummy0;tentativeconfirmation remainsoriginalIoU',
 loss='masked listwiseCE with no-match class;positive candidates share numerator via logsumexp;unknown masked in denominator;no-positive rows targetno-match;candidate prior=log(cosine/.8)',
 optimizer='AdamW lr.001 wd.0001 batch128query rows;clip5;max60epochs;patience8,min_delta1e-6,epoch0eligible;unweightedvalidationCEonly;all3seeds;noalpha/biasthresholdsweep;bias0',
 evaluation='Freeze3selectedcheckpointsbeforetrackingvalidation;freezevalidationresultsummarybeforeevaluation;allpredeclaredarms/seedsreported;noevaluationselection',
 limitations='Development scenes previously inspected;masked unknown candidates and clean-source filtering underrepresent identitydrift;fixedKF query distribution differs from changed rollout;local CE not full differentiable Hungarian;no guaranteed improvement;not officialByteTrack or jointlytraineddetector')
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 layout=json.loads((previous.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
if __name__=='__main__':freeze();print('ASSOCIATION PROTOCOL FROZEN')
