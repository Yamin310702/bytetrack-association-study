import common122 as c
import csv,json,collections
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert (c.OUT/'evaluation_complete.json').exists();assert not (c.OUT/'selection.json').exists()
 rows=read(c.OUT/'tracking/train/metrics.csv');ix={(r['variant'],r['sequence']):r for r in rows};deltas=[];checks=[];passed=[]
 for arm,margin in p['margins'].items():
  good=True;minimum_delta=float('inf')
  for seed in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    b=ix[f'control_s{seed}',seq];n=ix[f'{arm}_s{seed}',seq];d={k:float(n[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']}
    ok=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=-1e-12;good&=ok;minimum_delta=min(minimum_delta,d['IDF1'])
    deltas.append(dict(arm=arm,margin=margin,seed=seed,sequence=seq,**{f'delta_{k}':v for k,v in d.items()},safety_pass=ok))
  primary=ix[f'{arm}_s{p["primary_seed"]}','COMBINED_SEQ'];base=ix[f'control_s{p["primary_seed"]}','COMBINED_SEQ'];strict=int(primary['IDSW'])<int(base['IDSW']);good&=strict
  checks.append(dict(arm=arm,margin=margin,passes_all_scene_seed_safety=all(r['safety_pass'] for r in deltas if r['arm']==arm),strict_primary_IDSW_improvement=strict,accepted=good,primary_IDSW=int(primary['IDSW']),minimum_IDF1_delta=minimum_delta))
  if good:passed.append((int(primary['IDSW']),-minimum_delta,-margin,arm))
 chosen=sorted(passed)[0][-1] if passed else None
 selection=dict(selected_arm=chosen,selected_margin=p['margins'][chosen] if chosen else None,retain='new training-only candidate, pending separate frozen validation' if chosen else 'V95',checks=checks,metrics_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),all_settings_reported=True,no_external_selection=True,independent_validation=False)
 c.save(c.OUT/'selection.json',selection);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json')));c.write(c.OUT/'deltas.csv',deltas)
 stats=read(c.OUT/'joint_frame_stats.csv');mechanism=[]
 for arm in p['margins']:
  ss=[r for r in stats if r['arm']==arm]
  mechanism.append(dict(arm=arm,frames_with_joint_candidates=len(ss),changed_frames=sum(int(r['removed_pairs'])+int(r['added_pairs'])>0 for r in ss),**{k:sum(int(r[k]) for r in ss) for k in ['removed_pairs','added_pairs','candidate_lost_takeovers','allowed_lost_takeovers','selected_lost_takeovers']}))
 c.write(c.OUT/'mechanism_summary.csv',mechanism)
 times=read(c.OUT/'runtime.csv');runtime=[]
 for arm in ['control']+list(p['margins']):
  ss=[r for r in times if r['arm']==arm and r['in_summary']=='True']
  runtime.append(dict(arm=arm,frames=len(ss),mean_motion_ms=sum(float(r['motion_ms']) for r in ss)/len(ss),mean_tracking_with_planner_ms=sum(float(r['tracking_with_planner_ms']) for r in ss)/len(ss),mean_core_motion_tracking_ms=sum(float(r['motion_ms'])+float(r['tracking_with_planner_ms']) for r in ss)/len(ss),scope='CPU1thread,first10/probeframesexcluded;prototypeplanning/debugoverheadincluded;notpipelineFPS'))
 c.write(c.OUT/'runtime_summary.csv',runtime);c.save(c.OUT/'decision_summary.json',dict(selection=selection,mechanism=mechanism,runtime=runtime));print(json.dumps(selection,indent=2));print(json.dumps(mechanism,indent=2))
if __name__=='__main__':main()
