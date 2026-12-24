"""Describe high-to-low displacements in the locked causal replay, no rerun."""
import common122 as c
import gzip,pickle,json,csv,collections
import numpy as np
from pathlib import Path
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];details=[];summaries=[]
 for seq in p['scenes']:
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  with gzip.open(c.OUT/'changed_decisions'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:r=pickle.load(h)
    except EOFError:break
    f=r['frame'];d=dd[off[f-1]:off[f]];before={tid:(k,name) for tid,k,name,ov in r['baseline']};after={tid:(k,name) for tid,k,name,ov in r['selected']};used={k for tid,k,name,ov in r['selected']};events={e['det_index']:e for e in r['events']}
    for tid,(old,stage) in before.items():
     if stage!='high' or tid not in after or after[tid][1]=='high':continue
     new,name=after[tid];ev=events.get(old);event=None if ev is None else ev['stage']
     details.append(dict(scene=seq,arm=r['arm'],frame=f,source=tid,old_high_det=old,new_low_det=new,high_score=float(d[old,4]),low_score=float(d[new,4]),released_high_reassigned_confirmed=old in used,released_high_event=event,released_high_track=None if ev is None else ev['track_id'],new_low_stage=name))
 for arm in p['margins']:
  rr=[r for r in details if r['arm']==arm]
  summaries.append(dict(arm=arm,high_to_low_displacements=len(rr),released_high_births=sum(r['released_high_event']=='birth' for r in rr),released_high_confirmations=sum(r['released_high_event']=='confirmation' for r in rr),released_high_other_confirmed_assignments=sum(r['released_high_reassigned_confirmed'] for r in rr),per_scene={seq:sum(r['scene']==seq for r in rr) for seq in p['scenes']}))
 c.write(c.OUT/'high_low_displacements.csv',details);c.save(c.OUT/'priority_audit.json',dict(summary=summaries,limitations='Same-state planned sequential assignments versus actual joint choices on the changed trajectory. A released high box creating a new tentative track is observed, but is not automatically a proven duplicate or the sole cause of a later IDSW. Candidate/context distribution changes also occur; this is not a separate isolated causal ablation. No parameters adjusted.'))
 print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
