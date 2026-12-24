"""One-time new-sequence forward. No GT import in the inference path."""
import common85 as a
import json,configparser,torch,numpy as np,csv
from model82 import load
from infer82 import letterbox,decode,encode,corrections
from tracker84 import Tracker
from fusion import load as loadrank,scorer

def main():
 p=a.verify();decision=a.OUT/'decision_lock.json';assert a.sha(decision)==json.loads((a.OUT/'decision_lock_hash.json').read_text())['sha256'];lock=json.loads(decision.read_text());assert a.sha(a.H/'inventory.json')==lock['unseen_inventory_sha256']
 for name,h in lock['external_protocol_sha256'].items():assert a.sha(a.H/name)==h
 receipt=json.loads((a.OUT/'external_extraction.json').read_text());assert receipt['development_decision_sha256']==a.sha(decision);seq=receipt['selected'];root=a.c.Path(receipt['data_root'])/'train'/seq;info=configparser.ConfigParser();info.read(root/'seqinfo.ini');q=info['Sequence'];N=int(q['seqLength']);fps=float(q['frameRate']);assert len(list((root/'img1').glob('*.jpg')))==N
 settings=dict(sequence=seq,frames=N,fps=fps,width=int(q['imWidth']),height=int(q['imHeight']),selected_gap=json.loads(decision.read_text())['selected_gap'],methods=p['methods'],development_decision_sha256=a.sha(decision),before_forward=True,GT_runtime=False);a.save(a.OUT/'external_forward_lock.json',settings)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);model,_=load(p['detector_motion_checkpoint']);rank,_=loadrank(a.c.b.verify()['models'][0]['path']);fn=scorer(rank);enc=a.module('v85_encoder',a.ROOT/'neural_recovery_reid/encoder.py');reid=enc.build();maps={};trackers={m:Tracker(fps,'Learned',fn,max_low_gap=p['max_low_gaps'][m],gate_mode='baseline') for m in p['methods']};rows={m:[] for m in trackers}
 for f in range(1,N+1):
  im,x,tr=letterbox(root/'img1'/f'{f:08d}.jpg' if (root/'img1'/f'{f:08d}.jpg').exists() else root/'img1'/f'{f:06d}.jpg')
  with torch.inference_mode():raw=model.detector(x);feature=model.features[0].detach().clone();d=decode(raw,tr);v=encode(enc,reid,im,d)
  for method,t in trackers.items():
   with torch.inference_mode():centres,_=corrections(model,t,maps,feature,tr,fps)
   out=t.update(d,v,centres);rows[method].extend([[ff,tid,left,top,right-left,bottom-top,score,-1,-1,-1] for ff,tid,left,top,right,bottom,score in out]);t.events=[]
  maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
  if f%100==0:print('UNSEEN',seq,f,'/',N,flush=True)
 for method,rr in rows.items():
  path=a.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
  a.save(path.with_suffix('.json'),dict(prediction_sha256=a.sha(path),same_new_detections_and_OSNet=True,GT_runtime=False))
 a.save(a.OUT/'external_layout.json',{seq:dict(validation_frames=N,first_original_frame=1)});a.verify();print('UNSEEN FORWARD COMPLETE',flush=True)
if __name__=='__main__':main()
