"""Read-only observer; predictions must reproduce original archived output byte-exact."""
from pathlib import Path
import os,sys,json,csv,gzip,argparse,hashlib,subprocess,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent;SOURCE=ROOT/'independent_dancetrack_v35/results'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(seq):
 import numpy as np,torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for rel in ['modular_bytetrack','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','shared_yolov8_motion/rollout_data_v31']:sys.path.insert(0,str(ROOT/rel))
 from tracker import Tracker
 from network import load,scorer
 summary=json.loads((OUT/'summary.json').read_text());assert seq in summary['deep_scenes'];seed=summary['deep_seed'];method=f'V31_rollout_data_s{seed}';info=next(s for s in json.loads((SOURCE/'readiness.json').read_text())['sequences'] if s['sequence']==seq);entry=next(e for e in json.loads((SOURCE/'methods.json').read_text()) if e['method']==method);assert sha(entry['path'])==entry['sha256'];model,_=load(entry['path']);score=scorer(model)
 capture=set()
 with (OUT/'events.csv').open() as h:
  for r in csv.DictReader(h):
   if r['sequence']==seq and int(r['seed'])==seed:capture.add(int(r['frame']))
 ledger=np.load(OUT/'ledger'/f'{seq}.npz');capture.update(int(f) for f in ledger['GT'][ledger[method+'_IDSW'],0])
 z=np.load(SOURCE/'cache'/f'{seq}.npz');assert sha(SOURCE/'cache'/f'{seq}.npz')==json.loads((SOURCE/'cache'/f'{seq}.json').read_text())['sha256'];snapshots=[];active=None;rows=[]
 def track_state(t):return dict(id=t.id,last_seen=t.last_seen,confirmed=t.confirmed,state=t.state,history=[dict(frame=h[0],box=h[1].tolist(),score=h[2]) for h in t.history[-2:]])
 def observer(frame,stage,pool,indices,pf,qf,mask,appearance,allowed,gallery):
  if active is None:return
  dp,dq=score(pf,qf);reward=appearance.copy();reward[mask]+=(dp-dq[:,None])[mask]
  active['stages'].append(dict(stage=stage,tracks=[track_state(t) for t in pool],indices=indices,allowed=allowed.tolist(),model_mask=mask.tolist(),appearance_prior=appearance.tolist(),pair_residual=dp.tolist(),no_match_residual=dq.tolist(),reward=reward.tolist(),cosine=pf[:,:,0].tolist(),IoU=pf[:,:,2].tolist()))
 t=Tracker(info['fps'],'Learned',score,observer)
 for f in range(1,info['frames']+1):
  active=dict(frame=f,pre_tracks=[track_state(q) for q in t.tracks],stages=[]) if f in capture else None;lo,hi=z['offsets'][f-1:f+1];before=len(t.events);out=t.update(z['boxes'][lo:hi],z['reid'][lo:hi]);rows.extend([[ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1] for ff,tid,x,y,x2,y2,ss in out])
  if active is not None:active['events']=t.events[before:];active['output_track_ids']=[int(v[1]) for v in out];snapshots.append(active)
  if f%200==0:print('OBSERVED',seq,f,'/',info['frames'],flush=True)
 original=SOURCE/'trackers'/method/'data'/f'{seq}.txt';reference=np.loadtxt(original,delimiter=',',ndmin=2);result=np.array(rows,float);assert result.shape==reference.shape and result.tobytes()==reference.tobytes(),'Observer altered rollout'
 p=OUT/'snapshots'/f'{seq}.json.gz';p.parent.mkdir(exist_ok=True)
 with gzip.open(p,'wt') as h:json.dump(dict(sequence=seq,seed=seed,frames=info['frames'],snapshots=snapshots,GT_used_in_tracker=False,capture_frames_selected_posthoc=True),h)
 p.with_suffix('.check.json').write_text(json.dumps(dict(sequence=seq,seed=seed,all_frames=info['frames'],output_rows=len(rows),observer_output_byte_exact=True,original_prediction_sha256=sha(original),snapshot_sha256=sha(p),MLP_sha256=entry['sha256'],GT_used_in_tracker=False),indent=2));print('OBSERVER PARITY PASS',seq,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);a=p.parse_args();main(a.scene)
