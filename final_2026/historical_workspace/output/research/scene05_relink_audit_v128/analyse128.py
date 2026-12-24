"""Explain all single-edge interventions, including adverse downstream effects."""
import run128 as c
import json,csv,collections,pickle
import numpy as np
def main():
 p=c.verify();rr=list(csv.DictReader(open(c.OUT/'tracking/audit/metrics.csv')));idx={r['variant']:r for r in rr if r['sequence']==c.SEQ};acts=json.loads((c.OUT/'actions.json').read_text());effects=[];details=[]
 def keys(m):return {(a['frame'],a['new_ID'],a['old_ID']) for a in acts[m]['actions']}
 fields=['IDTP','IDF1','IDSW','FN','FP','HOTA','Frag']
 for t in p['tasks']:
  if t['control']:continue
  m=t['method'];base=f'{t["arm"]}_s{t["seed"]}';row=dict(method=m,arm=t['arm'],seed=t['seed'],blocked_frame=t['block'][0],new_ID=t['block'][1],old_ID=t['block'][2])
  for k in fields:row[k]=float(idx[m][k]);row['delta_'+k]=float(idx[m][k])-float(idx[base][k])
  for reference in ['V95','retention_2s']:
   for k in fields:row['vs_'+reference+'_'+k]=float(idx[m][k])-float(idx[f'{reference}_s{t["seed"]}'][k])
  removed=keys(base)-keys(m);added=keys(m)-keys(base);row.update(removed_actions=len(removed),added_actions=len(added),downstream_reassignment=bool(added or len(removed)>1));effects.append(row)
  details.append(dict(method=m,blocked=t['block'],removed=sorted(removed),added=sorted(added),collisions_before=acts[base]['collisions'],collisions_after=acts[m]['collisions']))
 c.write(c.OUT/'single_block_effects.csv',effects);c.save(c.OUT/'action_cascades.json',details)
 aa=list(csv.DictReader(open(c.OUT/'identity_assignments.csv')));identity={(r['method'],int(r['GT_ID'])):r for r in aa};gtids=sorted({int(r['GT_ID']) for r in aa});attribution=[]
 for t in p['tasks']:
  if t['control']:continue
  method=t['method'];base=f'{t["arm"]}_s{t["seed"]}';total=0
  for gt in gtids:
   a=identity[base,gt];b=identity[method,gt];d=int(b['IDTP'])-int(a['IDTP']);total+=d
   if d:attribution.append(dict(method=method,GT_ID=gt,baseline_assigned_track=a['assigned_track'],blocked_assigned_track=b['assigned_track'],baseline_IDTP=int(a['IDTP']),blocked_IDTP=int(b['IDTP']),delta_IDTP=d))
  assert total==int(idx[method]['IDTP'])-int(idx[base]['IDTP'])
 c.write(c.OUT/'per_GT_changes.csv',attribution)
 exact=[]
 for s in p['seeds'][:2]:
  m=f'e030_s{s}_block_f283_n64_o57';a=np.loadtxt(c.OUT/'tracking/audit/MOT17/trackers'/m/'data'/f'{c.SEQ}.txt',delimiter=',',ndmin=2);b=np.loadtxt(c.OUT/'tracking/audit/MOT17/trackers'/f'e010_s{s}'/'data'/f'{c.SEQ}.txt',delimiter=',',ndmin=2);assert np.array_equal(a,b);exact.append(dict(seed=s,block_f283_recovers_exact_E10_array=True))
 def score(m,f,n,o):
  seed=int(m.rsplit('_s',1)[1]);arm=m.rsplit('_s',1)[0];z=json.loads((c.parent.OUT/'actions'/arm/f'{c.SEQ}.json').read_text());return next((r['advantage'] for r in z['actions'] if r['seed']==seed and (r['frame'],r['new_ID'],r['old_ID'])==(f,n,o)),None)
 c.save(c.OUT/'conclusion.json',dict(diagnostic_only=True,training_or_setting_updates=False,single_block_interventions=len(effects),control_arrays_exact=15,
  primary_cause='f254 new54->old29 merges GT23 into ID29 already dominated by GT14; blocking it improves Scene05 IDF1 in all10arm/seed contexts which execute it. Correctness of this intervention is offline evidence,not a deployable GT-free rule.',
  primary_seed1_E10=dict(before={k:idx['e010_s20261201'][k] for k in fields},after={k:idx['e010_s20261201_block_f254_n54_o29'][k] for k in fields},GT23_IDTP_change=16),
  later_epoch_additional_cause='f283 new64->old57 changes later67/68sourceallocation in seeds1/2; blocking it alone yields exactlyE10predictionarrays for both seeds. No claim of additive effects or tested jointblocking.',
  primary_seed3_E30_warning='Blockingf254 improvesIDF1butIDSW8->9versusownE30control;laterf278new61->old54andf291new68->old66replaceoriginalactions. Stillnotasafeuniformdeployedrule.',
  frozen_V95_retained=True,no_DanceTrack_access=True,exact_E10_recovery=exact))
 print('EFFECTS',len(effects),'FN invariant',all(r['delta_FN']==0 for r in effects),'f254 effects',[(r['arm'],r['seed'],r['delta_IDF1'],r['delta_IDSW']) for r in effects if r['blocked_frame']==254])
if __name__=='__main__':main()
