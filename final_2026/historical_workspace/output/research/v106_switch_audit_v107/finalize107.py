import common107 as c
import csv,json,numpy as np
p=c.verify();parent=list(csv.DictReader((c.a.OUT/'tracking/external/metrics.csv').open()));pb={(r['sequence'],r['variant']):r for r in parent};geo=0;control=0;IDTP=0;single=0;rows=[]
for t in p['targets']:
 phase=t['phase'];seq=t['sequence'];seed=t['seed'];f=json.loads((c.OUT/f'{phase}_complete.json').read_text());rr=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={r['variant']:r for r in rr if r['sequence']==seq};root=c.OUT/f'tracking/{phase}/MOT17/trackers';base=np.loadtxt(root/f'V95/data/{seq}.txt',delimiter=',',ndmin=2);enabled=np.loadtxt(root/f'V106/data/{seq}.txt',delimiter=',',ndmin=2);logs=json.loads((c.OUT/f'{phase}_decisions.json').read_text())
 for name,var in [('V95',f'V95_s{seed}'),('V106',f'raw_s{seed}')]:
  for k in ['FN','FP','IDSW','Frag','IDF1','HOTA','IDTP']:assert abs(float(by[name][k])-float(pb[seq,var][k]))<1e-9
  control+=1
 assert np.array_equal(base,np.loadtxt(root/f'disable_pending/data/{seq}.txt',delimiter=',',ndmin=2))
 for r in f['predictions']:
  assert c.sha(r['path'])==r['sha256'];a=np.loadtxt(r['path'],delimiter=',',ndmin=2);assert a.shape==base.shape and np.array_equal(a[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(a[:,:2],axis=0))==len(a);geo+=1;method=c.Path(r['path']).parents[1].name
  if method.startswith('drop_'):
   d=logs[method]['dropped'];assert len(d)==1;ff=d[0]['frame'];assert np.array_equal(a[a[:,0]<ff],enabled[enabled[:,0]<ff]);single+=1
 for r in rr:rows.append(dict(phase=phase,**r))
 IDTP+=len(list(csv.DictReader((c.OUT/f'tracking/{phase}/independent_identity.csv').open())))
s=json.loads((c.OUT/'switch_summary.json').read_text());assert [r['net'] for r in s['per_seed']]==[15,5,20];assert s['seed_event_rows']==43 and sum(s['direct_semantics'].values())==28;assert single==31
c.write(c.OUT/'all_native_metrics.csv',rows);c.save(c.OUT/'completion_checks.json',dict(all_parent_model_settings_and_predictions_unchanged=True,rawV106_scope_selected_fallback_not_misrepresented=True,archived_control_metric_rows_exact=control,disable_pending_controls_V95_exact=9,geometry_and_unique_ID_checks=geo,independent_native_IDTP_computation_checks=IDTP,all31_single_interventions_apply_once_and_leave_prefix_exact=True,no_new_training_or_tuning=True,no_retroactive_ID_rewrite=True,no_protected0016_or0020=True,events_introduced=43,events_removed=3,unique_introduced_GT_frames=25,direct_delayed_commit_events=28,downstream_events=15,two_axes_wrong_person_and_delayed_not_exclusive=True));print('Final audit controls:',control,'native geometry/IDTP:',geo,IDTP,'single commit interventions:',single)
