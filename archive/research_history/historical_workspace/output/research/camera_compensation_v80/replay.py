import boot as b
import torch,numpy as np,json,csv,collections,argparse
from fusion import load,scorer
from tracker import Tracker
from registration import accepted_delta
from register import entries
def main(phase):
 p=b.verify();b.time_check();torch.set_num_threads(1);settings=json.loads((b.OUT/'plan.json').read_text())['settings'];chosen=None if phase=='validation' else json.loads((b.OUT/'selection.json').read_text())['selected'];arms=[('V71',None)]+[(s['name'],s['minimum_inlier_fraction']) for s in settings if phase=='validation' or s['name']==chosen];checks=[];audit=[];methods=[];layout={};owner=b.module('v80_offline_owner',b.ROOT/'recovery_failure_audit_v43/labels.py').owner
 for e in entries(phase):
  b.time_check();seq=e['sequence'];seed=e['seed'];info=e['info'];first=e['measure_first'];last=info['validation_frames'];layout[seq]=dict(validation_frames=last-first+1,first_original_frame=info['first_original_frame']+first-1);cp=b.OUT/'camera'/phase/f's{seed}'/f'{seq}.json';camera=json.loads(cp.read_text());assert len(camera)==last;gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f+info['first_original_frame']-1] for f in range(1,last+1)};memo={}
  def own(f,box):
   k=(int(f),np.asarray(box,np.float64).tobytes())
   if k not in memo:memo[k]=owner(box,gg[int(f)])
   return memo[k]
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  base,_=load(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(base)
  for arm,quality in arms:
   t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[];counts=collections.Counter();stagecounts=collections.defaultdict(collections.Counter);applied=0
   for f in range(1,last+1):
    if f%100==0:b.time_check()
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];delta=np.zeros(2) if quality is None else accepted_delta(camera[f-1],quality);t.camera_delta=delta;applied+=int(np.any(delta));out=t.update(d,v)
    if f>=first:
     rows.extend([[ff-first+1,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out]);target=[own(f,box[:4]) for box in d]
     for stage in t.stage_audits:
      cc=stagecounts[stage['stage']]
      for i,source in enumerate(stage['sources']):
       recent=[own(ff,box) for ff,box,sc in source['history']];go=own(source['gallery_frame'],source['gallery_box']) if source['gallery_box'] is not None else None;sg=recent[0] if source['confirmed'] and len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==go else recent[-1] if not source['confirmed'] and recent and recent[-1] is not None and recent[-1]==go else None;correct=[]
       for j,k in enumerate(stage['indices']):
        cc['all_eligible_pairs']+=1;allowed=bool(stage['allowed'][i,j]);cc['all_admitted_pairs']+=int(allowed);tg=target[k]
        if sg is None or tg is None:cc['unknown_eligible_pairs']+=1;cc['unknown_admitted_pairs']+=int(allowed);continue
        if sg==tg:cc['true_eligible_pairs']+=1;cc['true_blocked_pairs']+=int(not allowed);cc['true_admitted_pairs']+=int(allowed);correct.append(allowed)
        else:cc['false_eligible_pairs']+=1;cc['false_admitted_pairs']+=int(allowed)
       if correct:cc['correct_source_queries']+=1;cc['all_correct_candidates_blocked_queries']+=int(not any(correct))
    t.events=[]
   name=f'{arm}_s{seed}';path=b.OUT/'tracking'/phase/'MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
   b.save(path.with_suffix('.json'),dict(prediction_sha256=b.sha(path),GT_runtime=False,camera_GT_free=True));exact=None
   if arm=='V71':
    ref=b.V73/'results/label_tracking/selection/MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt' if phase=='validation' else b.V74/'results/tracking/validation_development_half/MOT17/trackers'/f'V71_s{seed}'/'data'/f'{seq}.txt';aa=np.asarray(rows);bb=np.loadtxt(ref,delimiter=',',ndmin=2);exact=aa.shape==bb.shape and aa.tobytes()==bb.tobytes();assert exact
   for stage,cc in stagecounts.items():audit.append(dict(phase=phase,sequence=seq,seed=seed,arm=arm,stage=stage,**dict(cc)))
   checks.append(dict(phase=phase,sequence=seq,seed=seed,arm=arm,frames=last,measured_frames=last-first+1,applied_camera_frames=applied,baseline_archive_exact=exact));methods.append(name);print('REPLAY',checks[-1],flush=True)
 b.save(b.OUT/f'methods_{phase}.json',list(dict.fromkeys(methods)));b.save(b.OUT/f'layout_{phase}.json',layout);b.save(b.OUT/f'replay_checks_{phase}.json',checks);b.write(b.OUT/f'candidate_counts_{phase}.csv',audit);b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','comparison'],required=True);main(a.parse_args().phase)
