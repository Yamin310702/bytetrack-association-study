import common85 as a
import csv,json,numpy as np,collections
read=lambda f:list(csv.DictReader(f.open()))
p=a.verify();episodes=read(a.OUT/'occlusion_episodes.csv');by={(r['method'],r['episode']):r for r in episodes};prior=read(a.c.HERE/'failure_audit/cases35.csv');rows=[]
for r in prior:
 x=by['gap16',r['episode']];rows.append(dict(episode=r['episode'],original_category=r['primary_category'],gap4_outcome=by['V82',r['episode']]['category'],gap16_outcome=x['category'],rescued=x['safe_same']=='True',gap16_handoff=x['old_ID_handoff']))
a.write(a.OUT/'original35_comparison.csv',rows)
# Extended recovery decisions: local conservative crop owner vs most recent prior CLEAR GT for that predicted track.
parent=a.c.b.c.verify();owner=a.module('v85_action_owner',a.ROOT/'recovery_failure_audit_v43/labels.py').owner;actions=[r for r in read(a.OUT/'recovery_actions.csv') if r['method']=='gap16' and int(r['missing_gap'])>4];matches=[r for r in read(a.OUT/'tracking/validation/CLEAR_matches.csv') if r['variant']=='gap16'];out=[]
for inp in parent['full_inputs']:
 seq=inp['sequence'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);z=np.load(next(x['path'] for x in p['data'] if x['scene']==seq))
 for r in [r for r in actions if r['scene']==seq]:
  f=int(r['frame']);lo,hi=z['offsets'][f-1:f+1];box=z['boxes'][lo:hi][int(r['det_index']),:4];current=owner(box,gt[gt[:,0]==f]);past=[m for m in matches if m['sequence']==seq and m['track_id']==r['track_id'] and int(m['frame'])+p['boundaries'][seq]<f];previous=int(max(past,key=lambda m:int(m['frame']))['gt_id']) if past else None;category='unknown_or_ambiguous' if current is None or previous is None else 'same_as_prior_CLEAR_GT' if current==previous else 'different_from_prior_CLEAR_GT';out.append(dict(**r,current_unique_owner=current,prior_CLEAR_GT=previous,diagnostic=category))
a.write(a.OUT/'extended30_owner_audit.csv',out);a.save(a.OUT/'extended30_owner_summary.json',dict(N=len(out),counts=dict(collections.Counter(r['diagnostic'] for r in out)),not_causal='Diagnostic compares unique cropowner with most recent evaluator GT of the track. Unknown not forced into negative/positive. GT only offline.'))
print((a.OUT/'extended30_owner_summary.json').read_text())
