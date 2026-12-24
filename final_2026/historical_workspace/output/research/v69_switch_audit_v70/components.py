"""Head contribution audit on identical observed features; no learning."""
from boot import c,OUT,OLD,NEW
import json,csv,torch,numpy as np,collections
from fusion import load
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();torch.set_num_threads(1);extra=read(OUT/'additional_switches.csv');qs=[json.loads(x) for x in (OUT/'changed_queries.jsonl').open()];hits=read(c.OUT/'tracking/validation_development_half/CLEAR_matches.csv');rivals={};rows=[]
 for seed in p['seeds']:
  row,_=load(c.OUT/'models/row_control'/f's{seed}'/'best.pt')
  for r in extra:
   if int(r['seed'])!=seed or r['same_state_assignment_changed']!='True':continue
   q=next(q for q in qs if q['method']==NEW and q['seed']==seed and q['sequence']==r['sequence'] and q['frame']==int(r['frame']) and q['stage']==r['stage'] and q['track_id']==int(r['track_id']));edge=next(e for e in q['edges'] if e['det_index']==q['new_det']);pp=torch.tensor([[edge['pair_features']]],dtype=torch.float32);qq=torch.tensor([edge['query_features']],dtype=torch.float32)
   with torch.no_grad():a,b,dd=row(pp,qq,True)
   row_reward=edge['old_reward']+float(dd['delta'][0,0])-edge['old_delta'];mo=edge['new_alpha']*edge['new_motion']-edge['old_alpha']*edge['old_motion'];ap=(1-edge['new_alpha'])*edge['new_appearance']-(1-edge['old_alpha'])*edge['old_appearance'];no=edge['old_no_match_delta']-edge['new_no_match_delta'];assert abs(mo+ap+no-edge['score_change'])<5e-6
   rows.append(dict(seed=seed,sequence=r['sequence'],frame=int(r['frame']),original_frame=int(r['original_frame']),stage=r['stage'],track_id=int(r['track_id']),GT=int(r['GT']),gap=int(r['gap']),V66_reward=edge['old_reward'],row_control_reward=row_reward,V69_reward=edge['new_reward'],score_change=edge['score_change'],motion_contribution=mo,appearance_contribution=ap,no_match_contribution=no,strict_identity=r['strict_identity'],source_GT=r['source_GT'],target_GT=r['target_GT']))
 matches=collections.defaultdict(set)
 for r in hits:
  if r['IDSW']=='True':matches[r['variant']].add((r['sequence'],int(r['frame']),int(r['gt_id'])))
 control_overlap=sum((r['sequence'],int(r['frame']),int(r['GT'])) in matches[f"row_control_s{r['seed']}"] for r in extra)
 summary=dict(additional_switches=len(extra),same_additional_events_also_in_row_control=control_overlap,direct_score_crossings=len(rows),row_control_also_positive_on_direct_edge=sum(r['row_control_reward']>0 for r in rows),new_state_query_changes=dict(collections.Counter('reject_to_accept' if q['old_det'] is None else 'accept_to_reject' if q['new_det'] is None else 'different_candidate_or_rival' for q in qs if q['method']==NEW)))
 c.write(OUT/'direct_score_components.csv',rows);c.save(OUT/'component_summary.json',summary);print(json.dumps(summary,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
