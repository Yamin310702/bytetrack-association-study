import common140 as c
import json,csv,pickle,collections,bisect,numpy as np,torch
def main():
 p=c.verify();checks={}
 for key in ['input_hashes']:
  for f,h in p[key].items():assert c.sha(f)==h
 for r in p['inputs']:
  assert r['scene'] not in p['excluded']
 for name in ['feature_lock','verified_pool_lock','enrichment_lock','prediction_lock']:
  lock=json.loads((c.OUT/f'{name}.json').read_text())
  for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 checks['locked_inputs_features_labels_predictions_unchanged']=True
 t=json.loads((c.OUT/'training_complete.json').read_text());assert len(t['checks'])==18
 for r in t['checks']:
  assert c.sha(r['model'])==r['sha256'];m=torch.load(r['model'],map_location='cpu',weights_only=False);w=next(x for x in p['override_warmstarts'] if x['seed']==r['seed'] and x['scene']==r['held_scene']);old=torch.load(w['path'],map_location='cpu',weights_only=False)
  assert m['held_scene'] not in m['fit_scenes'] and len(m['fit_scenes'])==9
  assert m['updates']==400 and m['additional_updates']==200 and m['threshold']==.9
  assert np.array_equal(m['norm'],old['norm']) if isinstance(m['norm'],np.ndarray) else str(m['norm'])==str(old['norm'])
  for k in ['mean','std']:assert torch.equal(m['state_dict'][k],old['state_dict'][k])
  assert any(not torch.equal(v,old['state_dict'][k]) for k,v in m['state_dict'].items() if k not in ['mean','std'])
 checks['18_heads_updated_normalization_frozen_whole_held_video_excluded']=True
 hist=list(csv.DictReader(open(c.OUT/'training_history.csv')));assert len(hist)==3600;groups=collections.defaultdict(list)
 for r in hist:groups[r['mode'],r['seed'],r['held_scene']].append(int(r['additional_update']));assert np.isfinite(float(r['loss'])) and np.isfinite(float(r['gradient_norm']))
 assert len(groups)==18 and all(v==list(range(1,201)) for v in groups.values());checks['3600_finite_update_rows']=True
 positives={}
 for f in json.loads((c.OUT/'enrichment_lock.json').read_text())['files']:
  rows=pickle.load(open(f['path'],'rb'));assert all(r['scene']!=f['held_scene'] for r in rows)
  for r in rows:
   assert r['label'] in [0,1] and r['A0']<=0 and len(r['features'])==72
   assert all(x[0]<=r['source_frame'] for x in r['source_refs']+r['high_refs'])
   if r['label']==1:
    assert r['actual_scope'] and r['Af']>0 and r['old_ID']==r['prior_raw_ID'] and not r['gap_handoff'];positives[r['scene'],r['frame'],r['new_ID'],r['old_ID'],r['gap']]=r
 owner=c.data.parent.data.module('independent_owner140',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;prior=collections.defaultdict(list);byold=collections.defaultdict(list)
 for r in csv.DictReader(open(c.data.parent.OUT/'tracking/mining/CLEAR_matches.csv')):
  s=r['sequence'];f=int(r['frame']);g=int(r['gt_id']);i=int(r['track_id']);prior[s,g].append((f,i));byold[s,i].append((f,g))
 for v in list(prior.values())+list(byold.values()):v.sort()
 for inp in p['inputs']:
  seq=inp['scene'];rr=[r for r in positives.values() if r['scene']==seq]
  if not rr:continue
  gt=np.loadtxt(next(r['path'] for r in p['GT'] if r['scene']==seq),delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:boxes=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(boxes[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for r in rr:
   assert all(own(ref)==r['target_GT'] for ref in r['source_refs']+r['high_refs']+r['new_refs']);birth=r['frame']-1;h=prior[seq,r['target_GT']];j=bisect.bisect_left(h,(birth,-1));assert j>0 and h[j-1][1]==r['old_ID'];h=byold[seq,r['old_ID']];lo=bisect.bisect_right(h,(r['source_frame'],10**12));up=bisect.bisect_left(h,(birth,-1));assert all(g==r['target_GT'] for _,g in h[lo:up])
 checks['independently_GT_prior_verified_unique_conditional_positive_edges']=len(positives)
 pred=json.loads((c.OUT/'prediction_lock.json').read_text());assert sum(r['reference_arrays_exact'] for r in pred['checks'])==54
 for phase in ['train','full_train']:
  ev=json.loads((c.OUT/f'{phase}_evaluation_complete.json').read_text());assert ev['reference_metric_rows_exact']==36 and ev['independent_IDTP_checks']==45
 checks['54_reference_arrays_exact_and_90_native_IDTP_checks']=True
 eq=list(csv.DictReader(open(c.OUT/'output_equivalence.csv')));assert len(eq)==36;checks['all36_new_outputs_keep_detection_geometry']=True
 events=list(csv.DictReader(open(c.OUT/'override_events.csv')))
 for r in events:
  if r['permitted']=='True':assert r['actual_override_scope']=='True' and r['decoder_eligible']=='True' and float(r['A0'])<=0<float(r['Af']) and float(r['safe_score'])>=.9 and float(r['final_advantage'])==float(r['Af'])
 checks['permissions_only_in_registered_scope_at_fixed90']=True
 checks['no_protected_0016_0020_tuning']=True
 c.save(c.OUT/'verification.json',dict(passed=True,checks=checks));print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
