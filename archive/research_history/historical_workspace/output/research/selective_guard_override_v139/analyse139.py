import common139 as c
import csv,json,pickle,collections,numpy as np
def compare(p,phase):
 rows=list(csv.DictReader(open(c.OUT/'tracking'/phase/'metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rows};deltas=[];rules=[]
 for ref in ['V129','V138']:
  failures=[]
  for s in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    a=idx[f'{ref}_s{s}',seq];b=idx[f'selective_override_s{s}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(reference=ref,seed=s,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
    if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=s,scene=seq,delta=d))
  strict=next(r for r in deltas if r['reference']==ref and r['seed']==p['primary_seed'] and r['sequence']=='COMBINED_SEQ')['delta_IDSW']<0;rules.append(dict(reference=ref,noninferior_all_scene_seed=not failures,strict_primary_IDSW_lower=strict,failures=failures))
 c.write(c.OUT/f'{phase}_deltas.csv',deltas);eq=[]
 for s in p['seeds']:
  for seq in p['scenes']:
   a=np.loadtxt(c.OUT/'tracking'/phase/'MOT17/trackers'/f'selective_override_s{s}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);b=np.loadtxt(c.OUT/'tracking'/phase/'MOT17/trackers'/f'V138_s{s}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);eq.append(dict(seed=s,scene=seq,exact_V138_output=bool(np.array_equal(a,b)),changed_output_ID_rows=int((a[:,1]!=b[:,1]).sum())))
 events=list(csv.DictReader(open(c.OUT/('override_events.csv' if phase=='train' else 'full_override_events.csv'))));stats=[]
 for s in p['seeds']:
  rr=[r for r in events if r['seed']==str(s)];scope=[r for r in rr if r['actual_override_scope']=='True'];permit=[r for r in scope if r['permitted']=='True'];stats.append(dict(seed=s,raw_eligible_candidate_events=len(rr),effective_override_opportunities=len(scope),permissions=len(permit),maximum_permission_score=max([float(r['safe_score']) for r in scope],default=None)))
 root='actions' if phase=='train' else 'full_actions';f62=[];changes=[];labels=pickle.load(open(c.parent.parent.parent.OUT/'natural_examples.pkl','rb'));lk={(r['scene'],r['frame'],r['new_ID']):r for r in labels if r['view']=='extended'}
 for seq in p['scenes']:
  a=json.loads((c.OUT/root/'selective_override'/f'{seq}.json').read_text());b=json.loads((c.OUT/root/'V138'/f'{seq}.json').read_text())
  for s in p['seeds']:
   acts={(r['frame'],r['new_ID'],r['old_ID']) for r in a['actions'] if r['seed']==s};old={(r['frame'],r['new_ID'],r['old_ID']) for r in b['actions'] if r['seed']==s}
   if seq=='MOT17-11-FRCNN':f62.append(dict(seed=s,correct_relink_kept=(62,17,6) in acts and not any(r['seed']==s and r['frame']==62 and r['new_ID']==17 for r in a['collisions'])))
   for typ,keys in [('added',acts-old),('removed',old-acts)]:
    for f,n,o in sorted(keys):r=lk[seq,f,n];j=r['candidate_IDs'].index(o);changes.append(dict(phase=phase,seed=s,scene=seq,change=typ,frame=f,new_ID=n,old_ID=o,original_label=int(r['labels'][j]),original_reason=r['reasons'][j]))
 c.write(c.OUT/f'{phase}_changed_actions.csv',changes)
 annotated=[]
 for r in events:
  if r['actual_override_scope']!='True':continue
  q=lk[r['scene'],int(r['frame']),int(r['new_ID'])];j=q['candidate_IDs'].index(int(r['old_ID']));y=int(q['labels'][j]);y=-1 if y==1 and int(q['source_conflict'][j])==1 else y;annotated.append(dict(**r,offline_action_label=y,offline_action_reason=q['reasons'][j]))
 c.write(c.OUT/f'{phase}_override_opportunities.csv',annotated)
 success=all(r['noninferior_all_scene_seed'] and r['strict_primary_IDSW_lower'] for r in rules) and all(r['correct_relink_kept'] for r in f62);summary=dict(phase=phase,success=success,rules=rules,f62=f62,score_statistics=stats,output_equivalence=eq,combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'],not_independent_validation=True);c.save(c.OUT/f'{phase}_comparison.json',summary)
 print(phase,'success',success,'exactV138',sum(r['exact_V138_output'] for r in eq),'/9','stats',stats,flush=True);print('COMBINED',[(r['variant'],r['IDSW'],round(float(r['IDF1']),6),r['FN']) for r in rows if r['sequence']=='COMBINED_SEQ'],flush=True);return summary
def main():
 p=c.verify();a=compare(p,'train');b=compare(p,'full_train') if (c.OUT/'full_evaluation_complete.json').exists() else None;lock=json.loads((c.OUT/'data_lock.json').read_text());safe=set();unsafe=set();act_safe=set();act_unsafe=set()
 for f in lock['files']:
  for r in pickle.load(open(f['path'],'rb')):
   key=r['scene'],r['frame'],r['new_ID'],r['old_ID']
   if r['label']==1:safe.add(key)
   elif r['label']==0:unsafe.add(key)
   if r['actual_scope'] and r['label']==1:act_safe.add(key)
   elif r['actual_scope'] and r['label']==0:act_unsafe.add(key)
 c.save(c.OUT/'training_unique_coverage.json',dict(unique_safe_edges=len(safe),unique_unsafe_edges=len(unsafe),unique_actual_scope_safe_edges=len(act_safe),unique_actual_scope_unsafe_edges=len(act_unsafe),actual_safe_keys=sorted(act_safe),actual_unsafe_keys=sorted(act_unsafe),fold_counts_not_independent=True));c.save(c.OUT/'selection.json',dict(selected='selective_override' if a['success'] else None,original_reference_retained=not a['success'],primary_prefix_success=a['success'],full_sequence_diagnostic_success=b['success'] if b else None,full_not_used_for_promotion=True,no_settings_changed_after_results=True))
if __name__=='__main__':main()
