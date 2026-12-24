import common as c
import torch,numpy as np,json,csv,shutil
from network import load,scorer
from recovery_tracker import Tracker
def main():
 p=c.prepare();torch.set_num_threads(1);original=c.module('v60_original_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;checks=[];candidate_audits=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];cp=c.OUT/'cache'/f's{seed}'/f'{scene}.npz';assert c.sha(cp)==json.loads(cp.with_suffix('.json').read_text())['cache_sha256']
  with np.load(cp) as zz:z={k:zz[k] for k in zz.files}
  mi=next(r for r in p['rank_models'] if r['seed']==seed);m,_=load(mi['path']);before={k:v.clone() for k,v in m.state_dict().items()};fn=scorer(m);trackers={a:Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline',weak_mode={'control':'off','raw_gap1':'raw','safe_gap1':'safe','safe_continuation':'safe_chain'}[a]) for a in p['arms']};plain=original(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');exports={a:[] for a in p['arms']}
  for f in range(1,e['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];keep=d[:,4]>=.10;ref=np.asarray(plain.update(d[keep],v[keep]),float)
   for arm,t in trackers.items():
    out=np.asarray(t.update(d,v),float)
    if arm=='control':assert out.shape==ref.shape and out.tobytes()==ref.tobytes(),'Off mode changed baseline'
    exports[arm].extend([[ff,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for ff,tid,x,y,x2,y2,s in out])
  archived=np.loadtxt(e['reference_prediction'],delimiter=',',ndmin=2);assert np.array_equal(np.asarray(exports['control']),archived);assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
  for arm,rows in exports.items():
   method=f'{arm}_s{seed}';target=c.OUT/'tracking/validation_development_half/MOT17/trackers'/method/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),ranker_sha256=c.sha(mi['path']),detector_model_sha256=next(r['sha256'] for r in p['detector_models'] if r['seed']==seed),GT_runtime=False));aa=[dict(seed=seed,sequence=scene,variant=method,**r) for r in trackers[arm].weak_audits];candidate_audits.extend(aa);print('REPLAY',scene,method,'weak assigned',sum(r['assigned'] for r in aa),flush=True)
  checks.append(dict(seed=seed,scene=scene,off_mode_numeric_byte_exact=True,control_equals_archived_epoch4=True,ranker_unchanged=True,GT_runtime=False))
 c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'weak_audits.json',candidate_audits);print('ALL REPLAYS COMPLETE',flush=True)
if __name__=='__main__':main()
