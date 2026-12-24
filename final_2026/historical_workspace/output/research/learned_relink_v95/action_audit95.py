"""Offline GT evidence for accepted links, never fed to selection/inference."""
import common95 as c
import json,numpy as np,collections,csv,bisect
from features95 import Stream

def main():
 p=c.verify();actions=json.loads((c.OUT/'internal_actions.json').read_text());actions=[r for r in actions if r['method'].startswith('NN_safe') and r['frame']>p['train_end'][r['scene']]];wanted=collections.defaultdict(list)
 for r in actions:wanted[r['scene'],r['frame'],r['new_ID']].append(r)
 owner=c.module('v95_action_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;hist=collections.defaultdict(list)
 for r in csv.DictReader(open(p['prefix_matches'])):
  if r['variant']=='V82':hist[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in hist.values():rr.sort()
 out=[]
 for inp in c.inputs():
  seq=inp['sequence'];N=p['prefix_end'][seq];frames,stages,off,dd,vv=c.load_scene(seq,N);g=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);g=g[g[:,0]<=N];gg={f:g[g[:,0]==f] for f in range(1,N+1)};memo={};stream=Stream(inp['info']['fps'])
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for f in range(1,N+1):
   d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]]
   for q in stream.queries(frames[f],stages.get(f),d,v):
    for act in wanted.get((seq,f,q['new_ID']),[]):
     src=next(x for x in q['candidates'] if x['old_ID']==act['old_ID']);new=[own(ref) for ref in q['new_refs']];old=[own(ref) for ref in src['high_refs']];ng=new[0] if new[0] is not None and new[0]==new[1] else None;og=old[0] if len(old)==2 and old[0] is not None and old[0]==old[1] else None;past=hist.get((seq,ng),[]);i=bisect.bisect_left(past,(q['birth'],-1));prior=past[i-1][1] if i else None;kind='same_person_high_memory' if ng is not None and og==ng else 'different_person_high_memory' if ng is not None and og is not None else 'unknown_ownership';out.append(dict(**act,new_GT=ng,source_high_GT=og,baseline_prior_ID=prior,source_equals_prior_ID=prior==act['old_ID'],GT_evidence=kind,EMA_cos_min=float(src['x'][2]),prediction_IoU=float(src['x'][8])))
   stream.step(frames[f]['events'],d,v)
 c.write(c.OUT/'accepted_link_GT_audit.csv',out);c.save(c.OUT/'accepted_link_GT_summary.json',{m:dict(collections.Counter(r['GT_evidence'] for r in out if r['method']==m)) for m in sorted({r['method'] for r in out})});print(json.dumps(out,indent=2));c.verify()
if __name__=='__main__':main()
