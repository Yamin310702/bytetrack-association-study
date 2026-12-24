"""Causal re-link timeline and predeclared guard success checks."""
import common138 as c
import csv,json,numpy as np,pickle,collections
def main():
 p=c.verify();rr=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rr};deltas=[];rules=[]
 for ref in ['V129','V137_frozen']:
  failures=[]
  for s in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    a=idx[f'{ref}_s{s}',seq];b=idx[f'no_match_guard_s{s}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(reference=ref,seed=s,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
    if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=s,scene=seq,delta=d))
  rules.append(dict(reference=ref,noninferior_every_scene_seed=not failures,failures=failures))
 strict=next(r for r in deltas if r['reference']=='V137_frozen' and r['seed']==p['seed2'] and r['sequence']=='COMBINED_SEQ')['delta_IDSW']<0;f62=[]
 logs={mode:{seq:json.loads((c.OUT/'actions'/mode/f'{seq}.json').read_text()) for seq in p['scenes']} for mode in p['modes']+p['diagnostics']}
 for s in p['seeds']:
  log=logs['no_match_guard']['MOT17-11-FRCNN'];a=[r for r in log['actions'] if r['seed']==s and (r['frame'],r['new_ID'],r['old_ID'])==(62,17,6)];cancel=any(r['seed']==s and r['frame']==62 and r['new_ID']==17 for r in log['collisions']);f62.append(dict(seed=s,correct_relink_accepted=bool(a) and not cancel,advantage=a[0]['advantage'] if a else None))
 passed=all(r['noninferior_every_scene_seed'] for r in rules) and strict and all(r['correct_relink_accepted'] for r in f62);c.write(c.OUT/'deltas.csv',deltas);c.save(c.OUT/'guard_result.json',dict(passes_requested_development_goal=passed,strict_seed2_IDSW_lower=strict,rules=rules,f62=f62,no_independent_validation=True,not_improvement_beyond_V129_claim=True))
 equality=[];diagnostics=[]
 for s in p['seeds']:
  for seq in p['scenes']:
   paths={a:c.OUT/'tracking/train/MOT17/trackers'/f'{a}_s{s}'/'data'/f'{seq}.txt' for a in p['modes']};arrays={a:np.loadtxt(f,delimiter=',',ndmin=2) for a,f in paths.items()};equality.append(dict(seed=s,scene=seq,guard_equals_V129=bool(np.array_equal(arrays['no_match_guard'],arrays['V129'])),guard_equals_frozen=bool(np.array_equal(arrays['no_match_guard'],arrays['V137_frozen'])),changed_output_ID_rows_vs_frozen=int((arrays['no_match_guard'][:,1]!=arrays['V137_frozen'][:,1]).sum())))
 for mode in p['diagnostics']:
  eq=0
  for seq in p['scenes']:
   paths=[c.OUT/'tracking/train/MOT17/trackers'/f'{a}_s{p["seed2"]}'/'data'/f'{seq}.txt' for a in [mode,'V129']];eq+=int(np.array_equal(np.loadtxt(paths[0],delimiter=',',ndmin=2),np.loadtxt(paths[1],delimiter=',',ndmin=2)))
  a=idx[f'{mode}_s{p["seed2"]}','COMBINED_SEQ'];diagnostics.append(dict(mode=mode,exact_V129_prefixes=eq,IDSW=int(a['IDSW']),IDF1=float(a['IDF1']),FN=int(a['FN'])))
 c.save(c.OUT/'output_equivalence.json',equality);c.save(c.OUT/'causal_intervention_results.json',diagnostics)
 events=list(csv.DictReader(open(c.OUT/'guard_candidate_events.csv')));candidatecases=[r for r in events if (r['scene']=='MOT17-05-FRCNN' and r['seed']==str(p['seed2']) and (r['frame'],r['new_ID'],r['old_ID']) in [('283','64','57'),('286','67','57'),('286','67','61')]) or (r['scene']=='MOT17-11-FRCNN' and (r['frame'],r['new_ID'],r['old_ID'])==('62','17','6'))];c.write(c.OUT/'key_guard_scores.csv',candidatecases)
 impacts=[]
 for seed in p['seeds']:
  er=[r for r in events if r['seed']==str(seed)];impacts.append(dict(seed=seed,raw_allowed_edges=len(er),baseline_nonpositive_edges=sum(float(r['prior_advantage'])<=0 for r in er),frozen_new_positive_edges_vetoed=sum(float(r['prior_advantage'])<=0 and float(r['frozen_advantage'])>0 for r in er)))
 c.save(c.OUT/'guard_coverage.json',dict(per_seed=impacts,scope='Raw structurally allowed prefix candidate edges; alias eligibility can still exclude an edge. Guard intentionally forbids all newly positive baseline-rejected candidates, including potential useful future re-links.'))
 matches=list(csv.DictReader(open(c.OUT/'tracking/train/CLEAR_matches.csv')));timeline=[r for r in matches if r['sequence']=='MOT17-05-FRCNN' and r['variant'] in [f'V129_s{p["seed2"]}',f'V137_frozen_s{p["seed2"]}',f'no_match_guard_s{p["seed2"]}'] and 259<=int(r['frame'])<=292 and (r['gt_id'] in ['25','26'] or r['track_id'] in ['57','61','64','67'])];c.write(c.OUT/'GT_output_timeline.csv',timeline)
 switches=[r for r in matches if r['sequence']=='MOT17-05-FRCNN' and r['variant'] in [f'V129_s{p["seed2"]}',f'V137_frozen_s{p["seed2"]}',f'no_match_guard_s{p["seed2"]}'] and r['IDSW']=='True'];c.write(c.OUT/'scene05_seed2_switches.csv',switches)
 labels=pickle.load(open(c.parent.parent.OUT/'natural_examples.pkl','rb'));lk={(r['scene'],r['frame'],r['new_ID']):r for r in labels if r['view']=='extended'};actions=[]
 for seq in p['scenes']:
  for s in p['seeds']:
   a={(r['frame'],r['new_ID'],r['old_ID']) for r in logs['no_match_guard'][seq]['actions'] if r['seed']==s};b={(r['frame'],r['new_ID'],r['old_ID']) for r in logs['V137_frozen'][seq]['actions'] if r['seed']==s}
   for change,keys in [('guard_added',a-b),('guard_removed',b-a)]:
    for f,n,o in sorted(keys):r=lk[seq,f,n];j=r['candidate_IDs'].index(o);actions.append(dict(scene=seq,seed=s,change=change,frame=f,new_ID=n,old_ID=o,original_pair_label=int(r['labels'][j]),original_pair_reason=r['reasons'][j]))
 c.write(c.OUT/'changed_actions.csv',actions)
 print('Guard passes:',passed,'guard exactly V129:',sum(r['guard_equals_V129'] for r in equality),'/9');print('DIAGNOSTICS',diagnostics);print('COMBINED',[(r['variant'],r['IDSW'],round(float(r['IDF1']),6),r['FN']) for r in rr if r['sequence']=='COMBINED_SEQ'])
if __name__=='__main__':main()
