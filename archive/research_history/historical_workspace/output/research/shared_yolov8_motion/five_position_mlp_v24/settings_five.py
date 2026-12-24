from pathlib import Path
import json,hashlib,csv,sys,os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PARENT=HERE.parent;ROOT=PARENT.parent;DATA=Path.home()/'Downloads/MOT17/train';V20=PARENT/'assignment_rivalry_v20/results';V22=PARENT/'postclip_sequence_v22/results';SEEDS=[20261201,20261202,20261203];GAPS=[1,2,4,8]
for p in [ROOT/'modular_bytetrack',ROOT/'modular_bytetrack/ambiguity_recovery',ROOT/'modular_bytetrack/lost_size_study',PARENT/'identity_joint_v10']:sys.path.insert(0,str(p))
from id_tracker import Tracker
from assignment import iou_matrix
import numpy as np

def save(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2))
def write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def split(phase):
    old=json.loads((V22/'layout.json').read_text())['splits']
    if phase!='train':return old[phase]
    result={}
    import configparser
    for scene in ['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']:
        conf=configparser.ConfigParser();conf.read(DATA/scene/'seqinfo.ini');result[scene]=dict(first_original_frame=1,validation_frames=json.loads((V20/scene/'complete.json').read_text())['frames'],fps=conf.getint('Sequence','frameRate'),width=conf.getint('Sequence','imWidth'),height=conf.getint('Sequence','imHeight'))
    return result

def cache_path(phase,scene):return V20/scene/'detections.npz' if phase=='train' else V22/'arms/original/tracking'/phase/'detections/s20261201_r640'/f'{scene}.npz'
def freeze():
    OUT.mkdir(parents=True,exist_ok=True);checkpoint=json.loads((V22/'plan.json').read_text())['checkpoints']['20261201'];plan=dict(task='Professor section3:train independent five-observation position MLP,compare centre predictors on fixed detections',seeds=SEEDS,frozen_detector=checkpoint,training_scene_windows=split('train'),validation_windows=split('validation'),evaluation_windows=split('evaluation'),
        detector='All predictor seeds use the SAME fixed A first-seed detector outputs;no YOLO training/new image forwards. Original preprocessing,not postclip NMS.',
        input='Five actual observed detection centres/timestamps;subtract last centre,divide each xy by last observed WH;10coords+5relative times(seconds)+query horizon(seconds)=16. Training-only standardization;constant feature std=1;clamp standardized inputs[-10,10]. No KF state or image features input.',
        output='Unbounded2D normalized displacement from last observed centre to requested future frame,not KF residual. NN centre=last_observed_centre+source_WH*MLP(input).',architecture='Linear16→32 ReLU→32 ReLU→2,1666parameters',
        train_data='GT-free KF-only replay,all eligible observed anchors with>=5observations;offline unique marked-person owner of each of last5 boxes must agree. Future GT centre labels at horizons1/2/4/8 within window. GT targets at all annotated visibility values;no current GT model input.',
        data_scope='Actual observed five-point histories;future no-observation horizons are simulated,not a natural-occlusion count. Train scenes04/05/11 first halves1393frames;validation09/13 complete636frames;no evaluation data in fit/scaler/early stopping.',
        optimizer='AdamW lr.001 wd.0001,clip5,batch256,maximum80epochs;validate SmoothL1beta.1 each epoch;patience12,min_delta1e-6;epoch0 eligible;earlier epoch ties. Same shuffling generator seed per model;no LR/architecture sweep.',
        predictors=['KF','CV5','MLP','BLEND'],blend='Professor alpha_KF=.5 fixed in advance: .5KF+.5NN,not validation tuned',
        runtime='Confirmed tracks >=5observations and elapsed1..8 use requested centre predictor;otherwise KF fallback. KF widths/state/covariance and all matching/lifecycle rules unchanged. MLP-only refers to eligible centre prediction,not a KF-free tracker. CV5=least-squares line fit to5observations/times.',
        evaluation_rule='Freeze3 best-epoch checkpoint hashes before full validation tracking;then freeze validation summary before evaluation. All3NNseeds reported,not bestseed. KF/CV5 fixed controls. Full windows reset per scene.',
        limitations='Development scenes seen in earlier studies,not pristine independent test. Clean GT-owner-filtered trajectories may underrepresent identity drift. Five positions cannot guarantee person identity. No end-to-end detector training in this experiment.',
        source_caches={phase:{scene:digest(cache_path(phase,scene)) for scene in split(phase)} for phase in ['train','validation','evaluation']})
    p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:save(p,plan)
    layout=json.loads((V22/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout);return plan
if __name__=='__main__':freeze();print('FIVE-POSITION PROTOCOL FROZEN')
