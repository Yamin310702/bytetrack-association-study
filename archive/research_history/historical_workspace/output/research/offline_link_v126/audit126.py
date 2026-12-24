"""Read-only gate funnel / global-margin reconstruction, no prediction rerun."""
import common126 as c
import numpy as np,csv,json
from link126 import endpoint
from features import assign
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];stats=read(c.OUT/'link_stats.csv');funnels=[];cases=[];exact=0
 for seq in p['scenes']:
  fps=next(r['info']['fps'] for r in c.source.verify()['inputs'] if r['sequence']==seq)
  for seed in p['seeds']:
   raw=np.loadtxt(c.OUT/'tracking/train/MOT17/trackers'/f'control_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);ids=sorted(set(raw[:,1].astype(int)));tracks={tid:raw[raw[:,1]==tid][np.argsort(raw[raw[:,1]==tid,0],kind='stable')] for tid in ids};K=len(ids);starts={tid:endpoint(x,fps,False) for tid,x in tracks.items()};ends={tid:endpoint(x,fps,True) for tid,x in tracks.items()}
   for arm,radius in p['configs'].items():
    out=np.loadtxt(c.OUT/'tracking/train/MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert raw.shape==out.shape and raw.tobytes()==out.tobytes(),(seq,seed,arm,'expected no links');exact+=1
    if radius is None:continue
    counts=dict(forward_time=0,within_gap=0,endpoints_ready=0,size_gate=0,geometry_gate=0,initial_assignment=0,global_margin_pass=0);R=np.zeros((K,K));allowed=np.zeros((K,K),bool);detail={}
    for i,a in enumerate(ids):
     for jj,b in enumerate(ids):
      dt=float(tracks[b][0,0]-tracks[a][-1,0]);gap=dt-1
      if dt<=0:continue
      counts['forward_time']+=1
      if gap>fps:continue
      counts['within_gap']+=1
      if ends[a] is None or starts[b] is None:continue
      counts['endpoints_ready']+=1;ca,wa,va=ends[a];cb,wb,vb=starts[b]
      if np.any(wa<=0) or np.any(wb<=0) or np.any(wb/wa<.5) or np.any(wb/wa>2):continue
      counts['size_gate']+=1;scale=np.maximum((wa+wb)/2,1.);forward=float(np.linalg.norm((ca+dt*va-cb)/scale));backward=float(np.linalg.norm((cb-dt*vb-ca)/scale));distance=max(forward,backward)
      if distance>radius:continue
      counts['geometry_gate']+=1;R[i,jj]=1-distance/radius-.1*gap/fps;allowed[i,jj]=True;detail[i,jj]=dict(source=int(a),target=int(b),source_end=int(tracks[a][-1,0]),target_start=int(tracks[b][0,0]),distance_WH=distance,reward=float(R[i,jj]))
    chosen=assign(R,allowed);objective=sum(R[i,jj] for i,jj in chosen);counts['initial_assignment']=len(chosen)
    for i,jj in chosen:
     alt=allowed.copy();alt[i,jj]=False;other=assign(R,alt);margin=float(objective-sum(R[ii,j] for ii,j in other));passed=margin>=.1;counts['global_margin_pass']+=passed;cases.append(dict(scene=seq,seed=seed,arm=arm,**detail[i,jj],global_margin=margin,passes=passed))
    old=next(r for r in stats if r['scene']==seq and int(r['seed'])==seed and r['arm']==arm);assert counts['geometry_gate']==int(old['candidates']) and counts['initial_assignment']==int(old['initial_assignment_links']) and counts['global_margin_pass']==int(old['selected_links'])
    funnels.append(dict(scene=seq,seed=seed,arm=arm,tracklets=K,**counts))
 c.write(c.OUT/'gate_funnel.csv',funnels);c.write(c.OUT/'rejected_link_candidates.csv',cases)
 if not (c.OUT/'links.csv').exists():
  with (c.OUT/'links.csv').open('w',newline='') as h:csv.writer(h).writerow(['scene','seed','arm','source','target','global_assignment_margin'])
 c.save(c.OUT/'audit_complete.json',dict(all_configs_prediction_arrays_exact=exact,trial_prediction_arrays_unchanged=27,total_trial_geometry_candidates=sum(r['geometry_gate'] for r in funnels),total_trial_initial_assignments=sum(r['initial_assignment'] for r in funnels),total_executed_links=sum(r['global_margin_pass'] for r in funnels),candidates=cases,selection_locked_before_audit=True,no_tracking_or_metric_rerun=True,GT_not_used_in_funnel=True,limits='Countsacross3seedsarenotindependentphysicalevents. Genericlinear-motionbaseline,nottrainedAFLink. Zerolinksisnocandidate/safety-marginheadroomundertheseconfigurations,notproofofflinelearningcannothelp.'));print(json.dumps(dict(cases=cases,primary_funnel=[r for r in funnels if r['seed']==p['primary_seed']]),indent=2))
if __name__=='__main__':main()
