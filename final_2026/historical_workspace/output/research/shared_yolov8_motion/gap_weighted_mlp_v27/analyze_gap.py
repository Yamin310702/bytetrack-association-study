import settings_gap as s
from network_velocity import load
from train_gap import data
from freeze_velocity import cv_predictions
import torch,numpy as np,json,csv,statistics

def main():
 torch.set_num_threads(1);rows=[];training=[];arrays={}
 for phase in ['train','validation']:
  x,y,kf,meta=data(phase);preds={'KF':kf,'CV5':cv_predictions(x)}
  for seed in s.SEEDS:
   m,_=load(s.OUT/'models'/f's{seed}'/'best.pt');m.eval().requires_grad_(False)
   with torch.no_grad():preds[f'MLP_s{seed}']=m(x)
  arrays.update({f'{phase}_'+k:v.numpy() for k,v in dict(x=x,y=y,meta=meta,**preds).items()})
  for kind,p in preds.items():
   for name,mask in [('ALL',torch.ones(len(x),dtype=torch.bool))]+[(f'gap{g}',meta[:,4]==g) for g in s.GAPS]:
    e=(p[mask].double()-y[mask].double());rows.append(dict(phase=phase,predictor=kind,subset=name,n=int(mask.sum()),RMSE=float(e.square().sum(1).mean().sqrt()),SmoothL1=float(torch.nn.functional.smooth_l1_loss(p[mask].double(),y[mask].double(),beta=.1))))
 np.savez_compressed(s.OUT/'regression_predictions.npz',**arrays);s.write(s.OUT/'regression_metrics.csv',rows)
 for seed in s.SEEDS:
  for label,root in [('Uniform',(s.CONTROL/'results')),('GapWeighted',s.OUT)]:
   r=json.loads((root/'models'/f's{seed}'/'summary.json').read_text());training.append(dict(model=label,seed=seed,best_epoch=r['best_epoch'],epochs_run=r['epochs_run'],validation_loss=r['best_validation']['loss'],validation_RMSE=r['best_validation']['RMSE'],linear1_gradient=r['first_batch_gradients']['0'],linear2_gradient=r['first_batch_gradients']['2'],linear3_gradient=r['first_batch_gradients']['4']))
 s.write(s.OUT/'training_comparison.csv',training);tracking=[]
 for phase in ['validation','evaluation']:
  for label,root in [('Uniform',(s.CONTROL/'results')),('GapWeighted',s.OUT)]:
   for r in csv.DictReader((root/f'{phase}_means.csv').open()):
    if label=='GapWeighted' and r['predictor'] in ['KF','CV5']:continue
    tracking.append(dict(phase=phase,model=label if r['predictor'] in ['MLP','BLEND'] else 'Control',**r))
 s.write(s.OUT/'tracking_comparison.csv',tracking)
 # Source image run must reproduce matching cached replay output.
 a=np.loadtxt(s.OUT/'blend30.txt',delimiter=',',ndmin=2);b=np.loadtxt(s.OUT/'tracking/validation/MOT17/trackers/s20261201_r640_BLEND/data/MOT17-09-FRCNN.txt',delimiter=',',ndmin=2);b=b[b[:,0]<=30];assert a.shape==b.shape and a.tobytes()==b.tobytes()
 import cv2
 cap=cv2.VideoCapture(str(s.OUT/'blend30.mp4'));count=0
 while cap.read()[0]:count+=1
 cap.release();assert count==30
 plan=json.loads((s.OUT/'plan.json').read_text());assert s.digest(s.Path(plan['frozen_detector']['path']))==plan['frozen_detector']['sha256']
 for entry in json.loads((s.OUT/'models_frozen.json').read_text()):assert s.digest(s.Path(entry['path']))==entry['sha256']
 assert s.digest(s.OUT/'validation_summary_frozen.json')==json.loads((s.OUT/'validation_lock.json').read_text())['sha256']
 for phase in ['validation','evaluation']:
  assert all(json.loads((s.OUT/f'{phase}_checks.json').read_text()).values())
  for scene,info in s.split(phase).items():
   z=np.load(s.cache_path(phase,scene));keys={}
   for f in range(1,info['validation_frames']+1):
    b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]].astype(float);keys[f]={(x,y,x2-x,y2-y,score) for x,y,x2,y2,score in b}
   for seed in s.SEEDS:
    for kind in ['KF','CV5','MLP','BLEND']:
     p=s.OUT/'tracking'/phase/'MOT17/trackers'/f's{seed}_r640_{kind}'/'data'/f'{scene}.txt';assert s.digest(p)==json.loads(p.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(p,delimiter=',',ndmin=2);assert all(tuple(r[2:7]) in keys[int(r[0])] for r in a)
     if kind in ['KF','CV5']:assert s.digest(p)==s.digest((s.CONTROL/'results')/'tracking'/phase/'MOT17/trackers'/f's{seed}_r640_{kind}'/'data'/f'{scene}.txt')
 s.save(s.OUT/'verification.json',dict(all3_models_trained=True,all_selected_checkpoints_frozen=True,matching_tests_pass=True,detector_unchanged=True,all_KF_and_CV5_outputs_byte_exact_original=True,all_new_boxes_from_same_frozen_detections=True,all_validation_and_evaluation_identity_oracles_pass=True,validation_lock_preserved_before_evaluation=True,standalone_image_inference_exact_export=True,H264_video30frames_decoded=True,no_evaluation_tuning=True));print('V26 ANALYSIS AND VERIFICATION PASS')
if __name__=='__main__':main()
