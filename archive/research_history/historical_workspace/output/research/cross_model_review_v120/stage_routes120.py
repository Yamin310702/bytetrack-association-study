"""Locate correct-person boxes relative to the recorded stage order, TRAIN-only."""
from pathlib import Path
import json,pickle,gzip,collections
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';rows=json.loads((OUT/'training_handoff_mechanisms.json').read_text());out=[]
for scene in sorted({r['scene'] for r in rows}):
 wanted={r['frame'] for r in rows if r['scene']==scene};frames={}
 with gzip.open(ROOT/'expanded_handoffs_v100/results/mining_traces'/f'{scene}.pkl.gz','rb') as h:
  while True:
   try:r=pickle.load(h)
   except EOFError:break
   if r['frame'] in wanted:frames[r['frame']]=r
 for r in [x for x in rows if x['scene']==scene]:
  groups=frames[r['frame']]['generators'][r['generator']];where=[i for i,g in enumerate(groups) if g['stage']==r['stage'] and any(q['source']==r['foreign_source'] and q['executed_selected']==r['det_index'] for q in g['rows'])];assert len(where)==1;gi=where[0];routes=[]
  for det in r['source_global_clean_detections']:
   allowed=[];selected=[]
   for i,g in enumerate(groups):
    for q in g['rows']:
     if det in q['det_indices']:allowed.append(dict(group=i,stage=g['stage'],source=q['source']))
     if q['executed_selected']==det:selected.append(dict(group=i,stage=g['stage'],source=q['source']))
   status='selected_in_earlier_stage' if any(s['group']<gi for s in selected) else 'allowed_in_same_stage_other_source' if any(s['group']==gi for s in allowed) else 'allowed_only_later_stage' if any(s['group']>gi for s in allowed) else 'not_in_any_recorded_allowed_row';routes.append(dict(det_index=det,status=status,allowed=allowed,executed=selected))
  out.append(dict(**r,source_correct_box_stage_routes=routes))
counts=collections.Counter(z['status'] for r in out for z in r['source_correct_box_stage_routes']);keys=lambda r:(r['scene'],r['frame'],r['source_GT'],r['current_GT'],r['det_index']);examples=[]
for key in sorted({keys(r) for r in out}):
 group=[r for r in out if keys(r)==key];representative=next((r for r in group if r['generator']=='V82'),group[0]);examples.append(dict(representative,repeat_policy_records=len(group),unique_stage_route_statuses=sorted({z['status'] for r in group for z in r['source_correct_box_stage_routes']})))
(OUT/'training_stage_routes.json').write_text(json.dumps(out,indent=2));summary=dict(records=len(out),unique_event_keys=len(examples),source_clean_box_route_counts=dict(counts),counts_are_box_policy_records_not_unique_events=True,representative_unique_cases=examples,no_tuning_or_new_policy=True);(OUT/'stage_route_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='representative_unique_cases'},indent=2))
for r in examples:print(r['scene'],r['frame'],r['stage'],f"GT{r['source_GT']}→GT{r['current_GT']}",r['source_person_detection_status'],r['unique_stage_route_statuses'],r['target_route'])
