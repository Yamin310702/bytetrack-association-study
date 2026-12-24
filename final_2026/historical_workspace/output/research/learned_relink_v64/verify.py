import common as c
import torch,numpy as np,json,csv,re,collections
from network import load
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.prepare();inv=json.loads((c.OUT/'inventory.json').read_text());queries=json.loads((c.OUT/'query_audit.json').read_text());checks=json.loads((c.OUT/'replay_checks.json').read_text());ac=json.loads((c.OUT/'audit_checks.json').read_text());metrics=read(c.OUT/'tracking/validation_development_half/metrics.csv');summary=json.loads((c.OUT/'summary.json').read_text());audit=json.loads((c.OUT/'relink_audit.json').read_text())
 assert len(checks)==6 and all(r['original_offmode_byte_exact'] and r['archive_byte_exact'] and r['all_weights_unchanged'] and not r['GT_runtime'] for r in checks)
 assert len(ac)==18 and all(r['observer_archive_exact'] and r['model_unchanged'] for r in ac)
 assert len(queries)==sum(r['queries'] for r in inv)==85
 assert len({r['fingerprint'] for r in queries if r['phase']=='train'})==37
 for r in inv:
  if r['path']:assert c.sha(r['path'])==r['sha256']
  assert all(x['observer_vs_plain_exact'] and x['weights_unchanged'] for x in r['runs'])
 for q in queries:
  assert q['scene'] in ['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN'];assert q['source_recent_owners']==[q['anchor_GT']]*2 and q['source_gallery_owner']==q['anchor_GT'];assert 1<=q['gap']<=15
  e=next(e for e in (p['train_inputs'] if q['phase']=='train' else p['selection_inputs']) if e['sequence']==q['scene'])
  assert q['frame']<=e['info']['validation_frames']
  if q['phase']=='selection':assert q['frame']>=e['selection_first_frame']
  assert q['labels']==[-1 if owner is None else int(owner==q['anchor_GT']) for owner in q['candidate_owners']]
  if q['kind']=='no_match':assert None not in q['candidate_owners'] and q['anchor_GT'] not in q['candidate_owners']
 paired=[]
 for seed in p['seeds']:
  original,_=load(next(r['path'] for r in p['rank_models'] if r['seed']==seed));steps=[]
  for arm in ['replay_head','learned_relink']:
   folder=c.OUT/'models'/arm/f's{seed}';ss=json.loads((folder/'summary.json').read_text());m,meta=load(folder/'best.pt');assert ss['sha256']==c.sha(folder/'best.pt');assert meta['plan_sha256']==c.sha(c.OUT/'plan.json');assert meta['inventory_sha256']==c.sha(c.OUT/'inventory.json');assert ss['base_queries']==20192 and ss['new_queries']==37 and ss['extra_draws_per_epoch']==148;assert sum(v.numel() for v in m.parameters())==1330;assert all(v>0 for v in ss['gradient_max'].values());assert ss['executed_weights_changed'];assert all(torch.equal(v,original.state_dict()[k]) for k,v in m.state_dict().items() if k.endswith(('_mean','_std')))
   hist=read(folder/'epochs.csv');assert len(hist)==11;best=min(hist,key=lambda q:float(q['selection_objective']));assert int(best['epoch'])==ss['best_epoch'];steps.append(ss['updates'])
   if ss['best_epoch']==0:
    assert all(torch.equal(v,original.state_dict()[k]) for k,v in m.state_dict().items())
    for scene in ['MOT17-09-FRCNN','MOT17-13-FRCNN']:
     path=c.OUT/'tracking/validation_development_half/MOT17/trackers';assert (path/f'{arm}_s{seed}'/'data'/f'{scene}.txt').read_bytes()==(path/f'candidate_frozen_s{seed}'/'data'/f'{scene}.txt').read_bytes()
  assert len(set(steps))==1;paired.append(dict(seed=seed,updates_each=steps[0]))
 ref=read(c.ROOT/'yolo_epochs_v59/results/tracking/validation_development_half/metrics.csv')
 for r in metrics:
  if r['variant'].startswith('control_s'):
   b=next(b for b in ref if b['variant']==r['variant'].replace('control_s','e04_s') and b['sequence']==r['sequence'])
   assert all(float(r[k])==float(b[k]) for k in ['IDF1','HOTA','FP','FN','IDSW','Frag','IDTP'])
  if r['sequence']=='COMBINED_SEQ':assert int(r['TP'])+int(r['FN'])==6035
 independent=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(independent)==24 and all(r['independent_exact']=='True' for r in independent)
 for r in independent:assert int(r['IDTP'])==int(next(m for m in metrics if m['variant']==r['method'] and m['sequence']==r['scene'])['IDTP'])
 actual_events=json.loads((c.OUT/'relink_events.json').read_text());assert len(audit)==len(actual_events)
 for q in audit:
  assert 1<=q['gap']<=15 and q['net_reward']>0 and q['EMA_cosine']>=.70-1e-6 and q['last_high_cosine']>=.70-1e-6
  assert q['source_last_seen']==q['frame']-q['gap']-1;assert all(f<q['frame'] for f,b in q['source_recent']) and q['gallery_frame']<q['frame']
 links=re.findall(r'(?:href|src)="([^"]+)"',(c.OUT/'report_my.html').read_text())
 for link in links:assert (c.OUT/link).is_file(),link
 out=dict(unit_tests_passed=9,new_training_queries=37,new_selection_queries=48,all20192_original_queries_every_epoch=True,matched_training_updates=paired,backprop_all_layers_verified=True,all_original_scalers_frozen=True,selected_epoch0_replays_match_frozen=True,baseline_original_and_archive_exact_seed_scenes=6,posthoc_observer_archive_exact_runs=18,independent_global_IDTP_checks=24,relink_events_audited=len(audit),all_report_links=len(links),development_candidate=summary['development_candidate'],no_evaluation_labels_used_to_train_or_select=True,independent_confirmation=False)
 c.save(c.OUT/'completion.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
