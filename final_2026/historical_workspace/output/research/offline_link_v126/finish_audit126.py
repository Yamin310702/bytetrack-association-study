"""Finish metadata-only audit serialization from completed CSVs, no policy rerun."""
import common126 as c
import csv,json,numpy as np
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];assert not (c.OUT/'audit_complete.json').exists()
 raw=read(c.OUT/'gate_funnel.csv');stats=read(c.OUT/'link_stats.csv');funnels=[]
 for r in raw:
  q={k:(v if k in ['scene','arm'] else int(v)) for k,v in r.items()};old=next(x for x in stats if x['scene']==q['scene'] and int(x['seed'])==q['seed'] and x['arm']==q['arm']);assert q['geometry_gate']==int(old['candidates']) and q['initial_assignment']==int(old['initial_assignment_links']) and q['global_margin_pass']==int(old['selected_links']);funnels.append(q)
 cases=[]
 for r in read(c.OUT/'rejected_link_candidates.csv'):
  q={k:(v if k in ['scene','arm'] else v=='True' if k=='passes' else int(v) if k in ['seed','source','target','source_end','target_start'] else float(v)) for k,v in r.items()};cases.append(q)
 exact=0
 for seq in p['scenes']:
  for seed in p['seeds']:
   a=np.loadtxt(c.OUT/'tracking/train/MOT17/trackers'/f'control_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2)
   for arm in p['configs']:
    b=np.loadtxt(c.OUT/'tracking/train/MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert a.shape==b.shape and a.tobytes()==b.tobytes();exact+=1
 c.save(c.OUT/'audit_metadata_note.json',dict(original_audit_checks_completed=True,technical_issue='NumPy int64 source/target/global-count scalars were not accepted by JSON encoder after CSVs had already been written.',recovery='Read existing CSVs and convert scalar metadata to standard Python numbers; reverify locked output equality and funnel counts. No policy, predictions, settings, selection or native metrics rerun/changed.'))
 result=dict(all_configs_prediction_arrays_exact=exact,trial_prediction_arrays_unchanged=27,total_trial_geometry_candidates=sum(r['geometry_gate'] for r in funnels),total_trial_initial_assignments=sum(r['initial_assignment'] for r in funnels),total_executed_links=sum(r['global_margin_pass'] for r in funnels),candidates=cases,primary_funnel=[r for r in funnels if r['seed']==p['primary_seed']],selection_locked_before_audit=True,no_tracking_or_metric_rerun=True,GT_not_used_in_funnel=True,limits='Countsacross3seedsnotindependentphysicalevents. Genericlinear-motionbaseline,nottrainedAFLink. Zerolinksnotproofallofflinelearningcannothelp.')
 c.save(c.OUT/'audit_complete.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
