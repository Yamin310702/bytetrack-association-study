"""Offline explanation AFTER the selection lock; no GT enters the policy."""
import common122 as c
import csv,json,gzip,pickle,collections
import numpy as np

def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 labels=c.module('labels122',c.ROOT/'recovery_failure_audit_v43/labels.py');rows=[];stats=[]
 for seq in p['scenes']:
  gt=np.loadtxt(next(x['GT'] for x in p['inputs'] if x['sequence']==seq),delimiter=',',ndmin=2);N=p['train_end'][seq];gt={f:gt[gt[:,0]==f] for f in range(1,N+1)}
  with np.load(next(r['path'] for r in p['cache'] if r['scene']==seq)) as z:off=z['offsets'][:N+1].copy();dd=z['boxes'][:off[-1]].copy()
  with gzip.open(c.OUT/'changed_decisions'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:r=pickle.load(h)
    except EOFError:break
    f=r['frame'];d=dd[off[f-1]:off[f]];pre={q['id']:q for q in r['pre']};before={(tid,k) for tid,k,_,_ in r['baseline']};after={(tid,k) for tid,k,_,_ in r['selected']}
    selected_takeovers={(a['source'],a['det']) for a in r['takeovers'] if a['allowed'] and (a['source'],a['det']) in after}
    for category,pairs in [('added',after-before),('removed',before-after)]:
     for tid,k in sorted(pairs):
      q=pre[tid];old=[labels.owner(b,gt[ff]) for ff,b,s in q['recent']];owner=old[-1] if len(old)>=2 and old[-1] is not None and old[-1]==old[-2] else None;target=labels.owner(d[k,:4],gt[f])
      label='unknown' if owner is None or target is None else ('consistent_person' if owner==target else 'different_person')
      rows.append(dict(scene=seq,arm=r['arm'],frame=f,category=category,source=tid,det=k,source_person=owner,target_person=target,crop_pair_label=label,gap=f-q['last_seen']-1,selected_lost_takeover=(tid,k) in selected_takeovers))
 for arm in p['margins']:
  rr=[r for r in rows if r['arm']==arm]
  for cat in ['added','removed']:
   a=[r for r in rr if r['category']==cat];cc=collections.Counter(r['crop_pair_label'] for r in a)
   stats.append(dict(arm=arm,category=cat,records=len(a),**{key:cc[key] for key in ['consistent_person','different_person','unknown']},selected_lost_takeover_records=sum(r['selected_lost_takeover'] for r in a)))
 with (c.OUT/'tracking/train/CLEAR_matches.csv').open() as h:matches=list(csv.DictReader(h))
 switches={}
 for arm in ['control']+list(p['margins']):
  for seed in p['seeds']:switches[arm,seed]={(r['sequence'],int(r['frame']),int(r['gt_id'])) for r in matches if r['variant']==f'{arm}_s{seed}' and r['IDSW']=='True'}
 changes=[]
 for arm in p['margins']:
  for seed in p['seeds']:
   b=switches['control',seed];a=switches[arm,seed];changes.append(dict(arm=arm,seed=seed,baseline_switches=len(b),new_total_switches=len(a),removed_baseline_switch_keys=len(b-a),new_switch_keys=len(a-b)))
 c.write(c.OUT/'changed_pair_GT_audit.csv',rows);c.write(c.OUT/'crop_consistency_summary.csv',stats);c.write(c.OUT/'switch_event_changes.csv',changes)
 c.save(c.OUT/'audit_complete.json',dict(changed_pair_records=len(rows),crop_consistency=stats,switch_event_changes=changes,GT_offline_only=True,selection_locked_before_audit=True,limitation='Two consecutive uniquely-owned past crops versus uniquely-owned current crop. Consistent-person crop labels do NOT prove correctness of the historical/canonical ID. Unknown/mixed cases remain unknown. Same-state planned sequential counterfactuals are not a full separate baseline trajectory.'))
 print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
