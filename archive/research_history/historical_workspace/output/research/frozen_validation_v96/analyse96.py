"""Descriptive audit only; no model or setting selection after holdout results."""
from pathlib import Path
import csv,json,hashlib,collections
import numpy as np
H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/'plan.json').read_text());complete=json.loads((P/'forward_complete.json').read_text());read=lambda f:list(csv.DictReader(f.open()));rows=read(P/'tracking/external/metrics.csv');lookup={(r['sequence'],r['variant']):r for r in rows};changes=[];comparisons=[];actions=[]
for scene in p['selected']+['COMBINED_SEQ']:
 b=lookup[scene,'V82']
 for model in p['models']:
  s=model['seed'];method=f'V95_s{s}';r=lookup[scene,method];d=dict(sequence=scene,seed=s,bias=model['bias']);d.update({f'delta_{k}':float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']});d['predeclared_success']=d['delta_IDSW']<0 and d['delta_FN']<=0 and d['delta_IDF1']>=0;changes.append(d)
for scene in p['selected']:
 traces=json.loads((P/'decisions'/f'{scene}.json').read_text());baseline=np.loadtxt(P/'tracking/external/MOT17/trackers/V82/data'/f'{scene}.txt',delimiter=',',ndmin=2)
 for model in p['models']:
  s=model['seed'];actual=np.loadtxt(P/'tracking/external/MOT17/trackers'/f'V95_s{s}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);assert actual.shape==baseline.shape and np.array_equal(actual[:,[0,2,3,4,5,6,7,8,9]],baseline[:,[0,2,3,4,5,6,7,8,9]]);assert all(len(set(actual[actual[:,0]==f,1]))==len(actual[actual[:,0]==f]) for f in np.unique(actual[:,0]));actions.append(dict(sequence=scene,seed=s,accepted_relinks=sum(r['seed']==s for r in traces['actions']),collision_resets=sum(r['seed']==s for r in traces['collisions']),query_decisions=sum(r['seed']==s for r in traces['decisions']),no_eligible_queries=sum(r['seed']==s and r['eligible_count']==0 for r in traces['decisions']),queries_with_eligible=sum(r['seed']==s and r['eligible_count']>0 for r in traces['decisions']),queries_with_positive_allowed_advantage=sum(r['seed']==s and r['max_advantage'] is not None and r['max_advantage']>0 for r in traces['decisions']),relabeled_output_rows=int((actual[:,1]!=baseline[:,1]).sum()),all_boxes_scores_order_exact=True))
matches=read(P/'tracking/external/CLEAR_matches.csv');switches=collections.defaultdict(set)
for r in matches:
 if r['IDSW'] in ['True','1']:switches[r['sequence'],r['variant']].add((int(r['frame']),int(r['gt_id'])))
for scene in p['selected']:
 for model in p['models']:
  s=model['seed'];base=switches[scene,'V82'];new=switches[scene,f'V95_s{s}'];comparisons.append(dict(sequence=scene,seed=s,added_switch_events=sorted(new-base),removed_switch_events=sorted(base-new),net_count=len(new)-len(base)))
summary=dict(scope=p['scope'],combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'],changes=changes,actions=actions,switch_event_comparison=comparisons,all3_seeds_pass_combined=all(r['predeclared_success'] for r in changes if r['sequence']=='COMBINED_SEQ'),no_model_promotion_or_tuning=True)
(P/'analysis.json').write_text(json.dumps(summary,indent=2))
for name,rr in [('changes.csv',changes),('action_counts.csv',actions)]:
 with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
print(json.dumps(dict(combined=summary['combined'],all3pass=summary['all3_seeds_pass_combined'],actions=actions),indent=2))
