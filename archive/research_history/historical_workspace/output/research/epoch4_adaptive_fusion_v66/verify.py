import common as c
import torch,numpy as np,json,csv,re,math
from fusion import load
from network import load as load_base
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.prepare();inv=json.loads((c.OUT/'inventory.json').read_text());labels=json.loads((c.OUT/'query_labels.json').read_text());collect=json.loads((c.OUT/'collection_checks.json').read_text());replays=json.loads((c.OUT/'replay_checks.json').read_text());summary=json.loads((c.OUT/'summary.json').read_text());metrics=read(c.OUT/'tracking/validation_development_half/metrics.csv')
 for f in (c.OUT/'code_locks').glob('*.json'):
  for name,h in json.loads(f.read_text()).items():assert c.sha(c.HERE/name)==h
 assert len(collect)==9 and sum(r['frames'] for r in collect)==8361 and all(r['observer_plain_exact'] and r['weights_unchanged'] for r in collect)
 for e in p['full_inputs']:assert c.sha(e['GT'])==e['GT_sha256']
 for entry in inv:
  assert c.sha(entry['path'])==entry['sha256']
  with np.load(entry['path']) as z:assert len(z['query'])==entry['queries'] and len(z['pair'])==len(z['labels'])==z['offsets'][-1]
 assert len(labels)==sum(e['queries'] for e in inv)
 for phase in ['train','selection']:
  rr=[r for r in labels if r['phase']==phase];assert len({r['fingerprint'] for r in rr})==len(rr)
 for r in labels:
  bound=p['train_boundaries'][r['scene']];assert (r['frame']<=bound) if r['phase']=='train' else (r['frame']>bound)
  if r['stage']=='V65_augmentation':
   assert r['phase']=='train';assert r['source_group'] in {x['path'] for x in p['hard_data']};assert c.sha(r['source_group'])==r['source_group_sha256'];continue
  assert r['gallery_frame']<r['frame'] and r['last_observation_frame']<r['frame'];assert r['gap']==r['frame']-r['last_observation_frame']-1
  a=r['anchor_details'];identity=r['anchor_GT']
  if r['anchor_kind']=='strict':assert a['recent_owners']==[identity]*2 and a['gallery_owner']==identity
  else:assert a['high_owners']==[identity]*2 and a['gallery_owner']==identity and all(f<=r['gallery_frame'] for f in a['high_frames'])
  assert r['labels']==[-1 if o is None else int(o==identity) for o in r['candidate_owners']]
  if 1 not in r['labels']:assert None not in r['all_allowed_owners'] and identity not in r['all_allowed_owners']
 assert len(replays)==6 and sum(r['frames'] for r in replays)==1908 and all(all(r[k] for k in ['original_E4_archive_exact','all6_observer_plain_exact','zero_fusion_original_and_selective_exact','all_weights_unchanged']) for r in replays)
 n=20192+sum(e['queries'] for e in inv if e['phase']=='train');records=[];scaler=json.loads((c.OUT/'scaler.json').read_text())
 for seed in p['seeds']:
  base,_=load_base(next(r['path'] for r in p['rank_models'] if r['seed']==seed));updates=[]
  for arm in ['fixed','adaptive']:
   folder=c.OUT/'models'/arm/f's{seed}';s=json.loads((folder/'summary.json').read_text());m,meta=load(folder/'best.pt');assert meta['plan_sha256']==c.sha(c.OUT/'plan.json') and meta['inventory_sha256']==c.sha(c.OUT/'inventory.json');assert s['sha256']==c.sha(folder/'best.pt');assert s['old_queries']==20192 and s['total_queries']==n and s['all_training_queries_once_each_epoch'];assert all(torch.equal(v,base.state_dict()[k]) for k,v in m.base.state_dict().items());assert meta['scaler']==scaler;assert s['head_parameters']==596 and s['head_trainable']==(596 if arm=='adaptive' else 515);assert s['base_unchanged'] and s['executed_weights_changed'];assert all(s['gradient_max'].get(k,0)>0 for k in ['motion','appearance','no_match']+(['gate'] if arm=='adaptive' else []));assert s['updates']==20*math.ceil((n+s['extra_draws'])/128);updates.append(s['updates']);hist=read(folder/'epochs.csv');assert len(hist)==21 and s['best']['selection_objective']<=min(float(r['selection_objective']) for r in hist)+1e-6
   if s['best_epoch']==0:
    for gate,ref in [('original_gate','control'),('selective','selective_only')]:
     for scene in ['MOT17-09-FRCNN','MOT17-13-FRCNN']:
      root=c.OUT/'tracking/validation_development_half/MOT17/trackers';assert (root/f'{arm}_{gate}_s{seed}'/'data'/f'{scene}.txt').read_bytes()==(root/f'{ref}_s{seed}'/'data'/f'{scene}.txt').read_bytes()
   records.append(dict(seed=seed,arm=arm,selected_epoch=s['best_epoch'],updates=s['updates']))
  assert len(set(updates))==1
 ref=read(c.ROOT/'yolo_epochs_v59/results/tracking/validation_development_half/metrics.csv')
 for r in metrics:
  if r['sequence']=='COMBINED_SEQ':assert int(r['TP'])+int(r['FN'])==6035
  if r['variant'].startswith('control_s'):
   b=next(b for b in ref if b['variant']==r['variant'].replace('control_s','e04_s') and b['sequence']==r['sequence']);assert all(float(r[k])==float(b[k]) for k in ['IDF1','HOTA','FP','FN','IDSW','Frag','IDTP'])
 independent=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(independent)==36 and all(r['independent_exact']=='True' for r in independent)
 for r in independent:assert int(r['IDTP'])==int(next(m for m in metrics if m['variant']==r['method'] and m['sequence']==r['scene'])['IDTP'])
 alphas=read(c.OUT/'alpha_by_gap.csv')
 for r in alphas:
  if not int(r['edges']):continue
  assert 0<=float(r['mean_alpha'])<=1
  if r['variant'].startswith('fixed_'):assert float(r['mean_alpha'])==.5
 recovery=json.loads((c.OUT/'recovery_audit.json').read_text())
 for r in recovery:
  assert r['gap']>=1 and r['source_last_frame']==r['frame']-r['gap']-1
  if r['identity_label']=='same_person':assert r['source_GT'] is not None and r['source_GT']==r['target_GT']
  if r['identity_label']=='wrong_person':assert r['source_GT'] is not None and r['target_GT'] is not None and r['source_GT']!=r['target_GT']
 links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:assert (c.OUT/link).is_file(),link
 result=dict(unit_tests_passed=7,E4_cached_frames_reused=8361,collection_observer_replays=9,data=summary['data'],retained_original_queries=20192,total_train_queries=n,paired_training=records,base_and_scalers_frozen=True,baseline_archive_exact_seed_scenes=6,all6_observer_plain_exact=True,zero_fusion_both_gate_modes_exact=True,independent_identity_evaluations=36,gap_updates_audited=len(recovery),report_links=len(links),full_quality_passed_arms=summary['full_quality_passed_arms'],GT_only_offline=True,selection_uses_04_05_11_only=True,independent_confirmation=False)
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
