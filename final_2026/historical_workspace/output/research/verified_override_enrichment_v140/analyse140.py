import common140 as c
import csv,json,pickle,collections,numpy as np
def main():
 p=c.verify();allresults={};deltas=[];f62={};changed=[];equiv=[]
 for phase in ['train','full_train']:
  rows=list(csv.DictReader(open(c.OUT/'tracking'/phase/'metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rows};result={}
  for mode in p['modes']:
   failures=[];strict=[]
   for ref in ['V138','V139']:
    for seed in p['seeds']:
     for seq in p['scenes']+['COMBINED_SEQ']:
      a=idx[f'{ref}_s{seed}',seq];b=idx[f'{mode}_s{seed}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag','IDTP']};deltas.append(dict(phase=phase,mode=mode,reference=ref,seed=seed,scene=seq,**d))
      if ref=='V138':
       if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=seed,scene=seq,delta=d))
       if seq=='COMBINED_SEQ' and d['IDSW']<0:strict.append(seed)
   result[mode]=dict(noninferior_all_scene_seed=not failures,strict_combined_IDSW_lower_seeds=strict,failures=failures)
  allresults[phase]=dict(comparisons=result,combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'])
  for mode in p['modes']:
   for seq in p['scenes']:
    N=p['train_end'][seq] if phase=='train' else next(r['frames'] for r in p['inputs'] if r['scene']==seq)
    acts=json.loads((c.OUT/'actions'/mode/f'{seq}.json').read_text());ref=json.loads((c.OUT/'actions'/'V138'/f'{seq}.json').read_text())
    for seed in p['seeds']:
     a={(r['frame'],r['new_ID'],r['old_ID']) for r in acts['actions'] if r['seed']==seed and r['frame']<=N};b={(r['frame'],r['new_ID'],r['old_ID']) for r in ref['actions'] if r['seed']==seed and r['frame']<=N}
     if seq=='MOT17-11-FRCNN':f62[mode,seed]=(62,17,6) in a and not any(r['seed']==seed and r['frame']==62 and r['new_ID']==17 for r in acts['collisions'])
     for kind,keys in [('added',a-b),('removed',b-a)]:
      for f,n,o in sorted(keys):changed.append(dict(phase=phase,mode=mode,seed=seed,scene=seq,change=kind,frame=f,new_ID=n,old_ID=o))
     path=c.OUT/'tracking'/phase/'MOT17/trackers';x=np.loadtxt(path/f'{mode}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);y=np.loadtxt(path/f'V138_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(x[:,[0,2,3,4,5,6]],y[:,[0,2,3,4,5,6]])
     equiv.append(dict(phase=phase,mode=mode,seed=seed,scene=seq,exact_V138_output=bool(np.array_equal(x,y)),changed_ID_rows=int((x[:,1]!=y[:,1]).sum())))
 selection={}
 for mode in p['modes']:
  passed=all(allresults[ph]['comparisons'][mode]['noninferior_all_scene_seed'] for ph in allresults) and bool(allresults['full_train']['comparisons'][mode]['strict_combined_IDSW_lower_seeds']) and all(f62[mode,s] for s in p['seeds'])
  selection[mode]=dict(success=passed,f62_correct_all3=all(f62[mode,s] for s in p['seeds']))
 events=list(csv.DictReader(open(c.OUT/'override_events.csv')));stats=[]
 for phase in ['train','full_train']:
  for mode in p['modes']:
   for seed in p['seeds']:
    rr=[r for r in events if r['mode']==mode and int(r['seed'])==seed and (phase=='full_train' or int(r['frame'])<=p['train_end'][r['scene']])];scope=[r for r in rr if r['actual_override_scope']=='True'];yes=[r for r in scope if r['permitted']=='True'];stats.append(dict(phase=phase,mode=mode,seed=seed,effective_opportunities=len(scope),permissions=len(yes),max_score=max([float(r['safe_score']) for r in scope],default=None)))
 unique={0:set(),1:set()};person={0:set(),1:set()};physical={0:set(),1:set()};obs=collections.Counter()
 for file in json.loads((c.OUT/'enrichment_lock.json').read_text())['files']:
  for r in pickle.load(open(file['path'],'rb')):
   y=r['label'];obs[y]+=1;unique[y].add((r['scene'],r['frame'],r['new_ID'],r['old_ID'],r['gap']));physical[y].add((r['scene'],r['frame'],r['new_ID'],r['old_ID']));person[y].add((r['scene'],r['target_GT']))
 coverage={str(y):dict(repeated_fit_edges=obs[y],unique_scenario_edges=len(unique[y]),unique_edges_ignoring_gap=len(physical[y]),unique_target_people=len(person[y])) for y in [1,0]}
 c.write(c.OUT/'comparison_deltas.csv',deltas);c.write(c.OUT/'changed_actions.csv',changed);c.write(c.OUT/'output_equivalence.csv',equiv);c.write(c.OUT/'permission_statistics.csv',stats);c.save(c.OUT/'coverage.json',coverage);c.save(c.OUT/'comparison.json',allresults);c.save(c.OUT/'selection.json',dict(arms=selection,selected=None if not any(r['success'] for r in selection.values()) else 'requires_matched_control_review',reference='V138',no_settings_changed_after_results=True,not_independent_validation=True))
 print(json.dumps(dict(selection=selection,coverage=coverage,stats=stats),indent=2))
 for ph,x in allresults.items():print(ph,[(r['variant'],r['IDSW'],r['FN'],round(float(r['IDF1']),6),round(float(r['HOTA']),6)) for r in x['combined']])
if __name__=='__main__':main()
