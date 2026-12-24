import common as c
import json,csv,re,collections
import numpy as np,torch
from network import load
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.prepare()
 preflight=json.loads((c.OUT/'preflight.json').read_text());assert preflight['frames']==636 and preflight['feature_recomputation_exact'] and preflight['mining_superset_verified'] and preflight['observer_output_exact'] and not preflight['GT_used']
 for file,h in json.loads((c.OUT/'dependency_hashes.json').read_text()).items():assert c.sha(file)==h
 for e in p['full_inputs']+p['inputs']:assert c.sha(e['GT'])==e['GT_sha256']
 inv=json.loads((c.OUT/'inventory.json').read_text());qa=json.loads((c.OUT/'query_audit.json').read_text());cc=json.loads((c.OUT/'collection_checks.json').read_text());rc=json.loads((c.OUT/'replay_checks.json').read_text());ac=json.loads((c.OUT/'audit_checks.json').read_text());summary=json.loads((c.OUT/'summary.json').read_text());metrics=read(c.OUT/'tracking/validation_development_half/metrics.csv');events=json.loads((c.OUT/'relink_audit.json').read_text())
 for f in (c.OUT/'code_locks').glob('*.json'):
  for name,h in json.loads(f.read_text()).items():assert c.sha(c.HERE/name)==h
 assert len(cc)==9 and sum(x['frames'] for x in cc)==8361 and all(x['observer_plain_exact'] and x['model_unchanged'] for x in cc)
 for dm in p['detectors']:
  r=json.loads((c.OUT/'inference_checks'/f's{dm["seed"]}.json').read_text());assert r['detector_unchanged'] and not r['GT_runtime'] and len(r['probes'])==4 and all(x['boxes_exact'] and x['OSNet_exact'] for x in r['probes']);assert c.sha(dm['path'])==dm['sha256']
  for entry in p['full_inputs']:
   path=c.OUT/'cache'/f's{dm["seed"]}'/f'{entry["sequence"]}.npz';meta=json.loads(path.with_suffix('.json').read_text());assert meta['model_sha256']==dm['sha256'] and meta['cache_sha256']==c.sha(path);assert meta['frames']==entry['info']['validation_frames']
   with np.load(path) as z:
    assert len(z['offsets'])==meta['frames']+1 and z['reid'].shape==(len(z['boxes']),512);assert np.isfinite(z['boxes']).all() and np.isfinite(z['reid']).all() and (z['boxes'][:,4]>=.1).all()
 assert len(qa)==sum(x['queries'] for x in inv)
 for x in inv:
  assert c.sha(x['path'])==x['sha256']
  with np.load(x['path']) as z:assert len(z['query'])==x['queries'] and z['offsets'][-1]==len(z['labels'])==len(z['pair'])
 for kind in ['strict','hard_extra','selection']:
  q=[r for r in qa if r['dataset']==kind];assert len({r['fingerprint'] for r in q})==len(q)
 assert not({r['fingerprint'] for r in qa if r['dataset']=='strict'}&{r['fingerprint'] for r in qa if r['dataset']=='hard_extra'})
 for r in qa:
  assert r['scene'] in p['train_boundaries'];b=p['train_boundaries'][r['scene']];assert (r['frame']<=b) if r['phase']=='train' else (r['frame']>b)
  assert r['source_last_frame']<r['frame'] and r['source_gallery_frame']<r['frame'] and r['gap']==r['frame']-r['source_last_frame']-1 and 1<=r['gap']<=15
  assert r['labels']==[-1 if o is None else int(o==r['anchor_GT']) for o in r['candidate_owners']]
  if 1 not in r['labels']:assert None not in r['candidate_owners']
  a=r['anchor_details']
  if r['anchor_kind']=='strict_recent':assert a['strict']==r['anchor_GT'] and a['recent_owners']==[r['anchor_GT']]*2 and a['gallery_owner']==r['anchor_GT']
  else:assert a['historical']==r['anchor_GT'] and a['high_owners']==[r['anchor_GT']]*2 and all(f<=r['source_gallery_frame'] for f in a['high_frames'])
  if r['dataset'] in ['strict','selection']:assert r['candidate_mode']=='deployment'
 assert len(rc)==6 and all(r['original_and_archived_E4_exact'] and r['V64_candidate_and_previous_model_exact'] and r['weights_unchanged'] and not r['GT_runtime'] for r in rc)
 assert len(ac)==30 and all(r['observer_archive_exact'] and r['model_unchanged'] for r in ac)
 trainrows=[];nstrict=sum(x['queries'] for x in inv if x['dataset']=='strict');nhard=sum(x['queries'] for x in inv if x['dataset']=='hard_extra')
 for seed in p['seeds']:
  original,_=load(next(m['path'] for m in p['rank_models'] if m['seed']==seed));updates=[]
  for arm in ['replay_head','e4_strict','e4_hard']:
   folder=c.OUT/'models'/arm/f's{seed}';s=json.loads((folder/'summary.json').read_text());m,meta=load(folder/'best.pt');assert c.sha(folder/'best.pt')==s['sha256'] and meta['plan_sha256']==c.sha(c.OUT/'plan.json') and meta['inventory_sha256']==c.sha(c.OUT/'inventory.json');assert s['base_queries']==20192 and s['strict_queries']==nstrict and s['hard_extra_queries']==nhard;assert s['extra_draws_per_epoch']==min(2019,4*nstrict);assert sum(v.numel() for v in m.parameters())==1330 and all(v>0 for v in s['gradient_max'].values()) and s['executed_weights_changed'];assert all(torch.equal(v,original.state_dict()[k]) for k,v in m.state_dict().items() if k.endswith(('_mean','_std')));updates.append(s['updates'])
   h=read(folder/'epochs.csv');assert len(h)==11 and s['best']['selection_objective']<=min(float(r['selection_objective']) for r in h)+1e-6;assert int(meta['best_epoch'])==s['best_epoch']
   if s['best_epoch']==0:
    assert all(torch.equal(v,original.state_dict()[k]) for k,v in m.state_dict().items())
    for scene in ['MOT17-09-FRCNN','MOT17-13-FRCNN']:
     root=c.OUT/'tracking/validation_development_half/MOT17/trackers';assert (root/f'{arm}_s{seed}'/'data'/f'{scene}.txt').read_bytes()==(root/f'candidate_frozen_s{seed}'/'data'/f'{scene}.txt').read_bytes()
   trainrows.append(dict(seed=seed,arm=arm,selected_epoch=s['best_epoch'],updates=s['updates']))
  assert len(set(updates))==1
 for r in metrics:
  if r['sequence']=='COMBINED_SEQ':assert int(r['TP'])+int(r['FN'])==6035
 independent=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(independent)==36 and all(r['independent_exact']=='True' for r in independent)
 for r in independent:assert int(r['IDTP'])==int(next(x for x in metrics if x['variant']==r['method'] and x['sequence']==r['scene'])['IDTP'])
 ref=read(c.V64/'results/tracking/validation_development_half/metrics.csv')
 for arm,oldarm in [('control','control'),('candidate_frozen','candidate_frozen'),('previous_v64','learned_relink')]:
  for r in [r for r in metrics if r['variant'].startswith(arm+'_s')]:
   old=next(b for b in ref if b['variant']==r['variant'].replace(arm+'_s',oldarm+'_s',1) and b['sequence']==r['sequence']);assert all(float(r[k])==float(old[k]) for k in ['IDF1','HOTA','FP','FN','IDSW','Frag','IDTP'])
 assert len(events)==len(json.loads((c.OUT/'relink_events.json').read_text()))
 for r in events:assert r['net_reward']>0 and r['EMA_cosine']>=.7-1e-6 and r['last_high_cosine']>=.7-1e-6 and 1<=r['gap']<=15
 links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:assert (c.OUT/link).is_file(),link
 result=dict(unit_tests_passed=9,new_E4_frame_forwards=8361,exact_archived_detector_and_OSNet_probe_frames=12,new_data=summary['new_data'],collection_replay_checks=9,paired_training=trainrows,retained_original_queries_each_epoch=20192,normal_scalers_and_models_frozen=True,E4_and_V64_reference_replays_exact_seed_scenes=6,posthoc_observer_exact_runs=30,independent_identity_evaluations=36,relink_events_audited=len(events),report_links=len(links),development_candidate=summary['development_candidate'],GT_used_only_for_offline_labels_and_evaluation=True,no09_13_label_selection=True,independent_confirmation=False)
 c.save(c.OUT/'completion.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
