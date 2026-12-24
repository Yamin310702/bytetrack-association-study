"""Freeze a development decision before any new-sequence images or GT are opened."""
import common85 as a
import json,csv
from transitions85 import measure
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=a.verify();metrics={r['variant']:r for r in read(a.OUT/'tracking/validation/combined_metrics.csv')};old=metrics['V82'];new=metrics['gap16'];d={k:float(new[k])-float(old[k]) for k in ['IDSW','FP','FN','Frag','IDF1','HOTA']};rr=read(a.OUT/'occlusion_episodes.csv');by={(r['method'],r['episode']):r for r in rr};common=[r['episode'] for r in rr if r['method']=='V82' and r['old_ID'] and by['gap16',r['episode']]['old_ID']];newhand=[k for k in common if by['V82',k]['old_ID_handoff']=='False' and by['gap16',k]['old_ID_handoff']=='True'];removed=[k for k in common if by['V82',k]['old_ID_handoff']=='True' and by['gap16',k]['old_ID_handoff']=='False'];safeold=sum(by['V82',k]['safe_same']=='True' for k in common);safenew=sum(by['gap16',k]['safe_same']=='True' for k in common);failed=[k for k in ['IDSW','FP','FN','Frag'] if d[k]>0]+[k for k in ['IDF1','HOTA'] if d[k]<0]
 if safenew<safeold:failed.append('safe_recovery')
 if newhand:failed.append('new_handoff_episodes')
 improved=any(d[k]<0 for k in ['IDSW','FP','FN','Frag']) or any(d[k]>0 for k in ['IDF1','HOTA']) or safenew>safeold
 transitions=measure(a.OUT/'tracking/validation',p['boundaries']);a.write(a.OUT/'track_GT_transitions.csv',transitions)
 transcounts={m:sum(r['method']==m for r in transitions) for m in p['methods']}
 if transcounts['gap16']>transcounts['V82']:failed.append('whole_video_track_GT_transitions')
 selected=16 if not failed and improved else 4
 cohort=[r['episode'] for r in rr if r['method']=='V82' and r['old_ID'] and r['safe_same']=='False'];rescued=[k for k in cohort if by['gap16',k]['safe_same']=='True'];regressed=[k for k in common if by['V82',k]['safe_same']=='True' and by['gap16',k]['safe_same']=='False']
 decision=dict(selected_gap=selected,whole_video_track_GT_transitions=transcounts,development_deltas=d,failed_conditions=failed,common_anchor_N=len(common),safe_before=safeold,safe_after=safenew,new_handoff_episodes=newhand,removed_handoff_episodes=removed,rescued_of_original35=rescued,regressed_previously_safe=regressed,decision_before_new_scene_access=True,external_compare='Report V82gap4 and gap16 once, with chosen gap locked here; never revise using external outcome.',metrics_sha256=a.sha(a.OUT/'tracking/validation/combined_metrics.csv'),episode_sha256=a.sha(a.OUT/'occlusion_episodes.csv'))
 decision['external_protocol_sha256']={n:a.sha(a.H/n) for n in ['download85.py','external85.py','evaluate_external85.py']}
 decision['unseen_inventory_sha256']=a.sha(a.H/'inventory.json')
 a.save(a.OUT/'decision_lock.json',decision);a.save(a.OUT/'decision_lock_hash.json',dict(sha256=a.sha(a.OUT/'decision_lock.json')));print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
