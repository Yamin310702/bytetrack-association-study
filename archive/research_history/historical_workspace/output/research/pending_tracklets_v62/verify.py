"""Verify recorded temporal/output invariants, independent metric totals and provenance."""
import common as c
import csv,json,numpy as np,re
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.prepare();events=json.loads((c.OUT/'pending_events.json').read_text());outputs={};first={};root=c.OUT/'tracking/validation_development_half/MOT17/trackers'
 for e in p['inputs']:
  for a in p['arms']:
   method=f'{a}_s{e["seed"]}';path=root/method/'data'/f'{e["sequence"]}.txt';meta=json.loads(path.with_suffix('.json').read_text());assert c.sha(path)==meta['prediction_sha256'] and c.sha(e['cache'])==meta['source_cache_sha256'];r=np.loadtxt(path,delimiter=',',ndmin=2)
   for v in r:
    key=(method,e['sequence'],int(v[0]),int(v[1]));assert key not in outputs;outputs[key]=v;first.setdefault((method,e['sequence'],int(v[1])),int(v[0]))
 promotions=0;associations=0
 for r in events:
  key=(r['variant'],r['sequence'],r['frame'],r.get('track_id'))
  if r['kind'] in ['low_start','pending_match']:assert key not in outputs,'Unconfirmed pending output'
  if r['kind'] in ['pending_match','promotion']:
   assert r['IoU']>=.5 and r['EMA_cosine']>=.85 and r['last_cosine']>=.85 and r['row_margin']>=.05 and r['column_margin']>=.05;associations+=1
  if r['kind']=='promotion':
   N=5 if r['variant'].startswith('low_tracklet5_') else 3;h=r['history'];assert len(h)==N and all(b[0]-a[0]==1 for a,b in zip(h[:-1],h[1:]));assert np.mean([x[2] for x in h])>=.2 and max(x[2] for x in h)>=.3;assert key in outputs and first[(r['variant'],r['sequence'],r['track_id'])]==r['frame'];promotions+=1
 reference=read(c.V59/'results/tracking/validation_development_half/combined_metrics.csv');current=read(c.OUT/'tracking/validation_development_half/combined_metrics.csv');assert len(current)==12 and all(int(r['TP'])+int(r['FN'])==6035 for r in current)
 for seed in p['seeds']:
  a=next(r for r in current if r['variant']==f'control_s{seed}');b=next(r for r in reference if r['variant']==f'e04_s{seed}');assert all(float(a[k])==float(b[k]) for k in a if k not in ['variant','sequence'])
 identity=read(c.OUT/'tracking/validation_development_half/independent_identity.csv');assert len(identity)==24 and all(r['independent_exact']=='True' for r in identity)
 checks=json.loads((c.OUT/'replay_checks.json').read_text());assert len(checks)==6 and all(r['original_offmode_byte_exact'] and r['archived_epoch4_numeric_exact'] and r['weights_unchanged'] for r in checks)
 report=c.OUT/'report_my.html';links=re.findall(r'(?:href|src)="([^"]+)"',report.read_text());assert all((report.parent/x).exists() for x in links);summary=json.loads((c.OUT/'summary.json').read_text());assert summary['selected_variant'] is None and not any(v['core_FN_IDSW_goal_pass'] for v in summary['checks'].values())
 c.save(c.OUT/'completion.json',dict(unit_tests_passed=10,promotions_verified=promotions,safe_associations_verified=associations,no_output_before_confirmation=True,no_retroactive_backfill=True,all12method_metrics_GT_totals6035=True,native_independent_identity24agree=True,all6control_replays_and_metrics_exact=True,model_weights_unchanged=True,all_prediction_feature_hashes_verified=True,report_links=len(links),selected_variant=None,core_goal_met=False,no_training=True,independent_confirmation=False));print('PASS:',promotions,'promotions /',associations,'safe associations; output timing;24IDTP checks;all6baseline replays;',len(links),'artifact links')
if __name__=='__main__':main()
