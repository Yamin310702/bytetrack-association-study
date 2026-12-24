"""Locked-results evidence and paired runtime; never changes policy settings."""
import common122 as c
import json,csv,gzip,pickle
import numpy as np
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];labels=c.module('labels_evidence122',c.ROOT/'recovery_failure_audit_v43/labels.py');details=read(c.OUT/'high_low_displacements.csv');out=[];example=None
 for seq in p['scenes']:
  gt=np.loadtxt(next(r['GT'] for r in p['inputs'] if r['sequence']==seq),delimiter=',',ndmin=2)
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  for r in details:
   if r['scene']!=seq:continue
   f=int(r['frame']);hi=int(r['old_high_det']);lo=int(r['new_low_det']);d=dd[off[f-1]:off[f]];g=gt[gt[:,0]==f];a=labels.owner(d[hi,:4],g);b=labels.owner(d[lo,:4],g)
   label='unknown' if a is None or b is None else ('same_person' if a==b else 'different_people')
   out.append(dict(**r,high_GT=a,low_GT=b,pair_label=label))
   if example is None and r['arm']==p['diagnostic_default'] and label=='same_person' and r['released_high_event']=='birth':
    example=dict(**out[-1],high_box=d[hi,:4].tolist(),low_box=d[lo,:4].tolist(),image=str(c.Path(next(x['images'] for x in p['inputs'] if x['sequence']==seq))/f'{f:06d}.jpg'),selection_rule='First in fixed scene order then frame/source order, defaultmargin.5, uniquely same-GT high/low pair, released high creates birth. Illustration only, not performance/config selection.')
 runtime=read(c.OUT/'runtime.csv');arms=['control']+list(p['margins']);keys=set.intersection(*[{(r['scene'],r['frame']) for r in runtime if r['arm']==arm and r['in_summary']=='True'} for arm in arms]);paired=[]
 for arm in arms:
  rr=[r for r in runtime if r['arm']==arm and (r['scene'],r['frame']) in keys]
  paired.append(dict(arm=arm,paired_frames=len(rr),mean_motion_ms=sum(float(x['motion_ms']) for x in rr)/len(rr),mean_tracking_ms=sum(float(x['tracking_with_planner_ms']) for x in rr)/len(rr),mean_core_ms=sum(float(x['motion_ms'])+float(x['tracking_with_planner_ms']) for x in rr)/len(rr)))
 c.write(c.OUT/'priority_pair_GT.csv',out);c.save(c.OUT/'illustration.json',example);c.write(c.OUT/'paired_runtime_summary.csv',paired)
 counts={arm:{key:sum(r['arm']==arm and r['pair_label']==key for r in out) for key in ['same_person','different_people','unknown']} for arm in p['margins']}
 c.save(c.OUT/'evidence_summary.json',dict(priority_pair_labels=counts,paired_runtime=paired,illustration=example,limitation='Conservative unique GT-IoU ownership only. Unknown pairs remain unknown. Counts are repeated frame decisions, not independent people or a proof that all extraIDSW come from this mechanism.'))
 print(json.dumps(dict(counts=counts,example=example,paired=paired),indent=2))
if __name__=='__main__':main()
