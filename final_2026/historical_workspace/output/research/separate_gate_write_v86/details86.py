import common86 as a
import csv,json,collections
read=lambda f:list(csv.DictReader(f.open()))
p=a.verify();rr=read(a.OUT/'occlusion_episodes.csv');by={(r['method'],r['episode']):r for r in rr};changes=[];brief={}
for method in ['gate_only','overlap_hold']:
 improved=[];regressed=[];noanchor=[]
 for r in [r for r in rr if r['method']=='V82']:
  n=by[method,r['episode']]
  if r['safe_same']=='False' and n['safe_same']=='True':improved.append(r['episode'])
  if r['safe_same']=='True' and n['safe_same']=='False':regressed.append(r['episode'])
  if r['old_ID'] and not n['old_ID']:noanchor.append(r['episode'])
  if r['category']!=n['category'] or r['old_ID_handoff']!=n['old_ID_handoff']:changes.append(dict(method=method,episode=r['episode'],before=r['category'],after=n['category'],before_handoff=r['old_ID_handoff'],after_handoff=n['old_ID_handoff']))
 brief[method]=dict(improved_safe_episodes=improved,regressed_safe_episodes=regressed,lost_pre_anchor=noanchor)
a.write(a.OUT/'case_changes.csv',changes);M=read(a.OUT/'tracking/validation/metrics.csv');scene=[]
for seq in p['boundaries']:
 base=next(r for r in M if r['sequence']==seq and r['variant']=='V82')
 for method in ['gate_only','overlap_hold']:
  n=next(r for r in M if r['sequence']==seq and r['variant']==method);scene.append(dict(scene=seq,method=method,**{k:float(n[k])-float(base[k]) for k in ['IDSW','FN','FP','Frag','IDF1','HOTA']}))
a.write(a.OUT/'per_scene_deltas.csv',scene);writes=json.loads((a.OUT/'appearance_writes.json').read_text());brief['write_blocking']=dict(blocked=sum(not r['write_allowed'] for r in writes),blocked_existing_gallery=sum(r['held_existing_gallery'] for r in writes),blocked_without_prior_gallery=sum(not r['write_allowed'] and not r['held_existing_gallery'] for r in writes));a.save(a.OUT/'posthoc_details.json',dict(posthoc_descriptive_only=True,no_tuning=True,**brief));print(json.dumps(brief,indent=2))
