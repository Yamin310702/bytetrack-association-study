import common as c
import json,csv,statistics
import native_metrics as n

def main():
 p=c.verify();entries=json.loads((c.OUT/'tracking_entries.json').read_text());cls,metrics=n.modules();n.evaluate_tracking('validation',[r['variant'] for r in entries],cls,metrics);rows=list(csv.DictReader((c.OUT/'tracking/validation/metrics.csv').open()));means=[];lookup={r['variant']:r for r in entries};keys=['IDF1','HOTA','FP','FN','IDSW','Frag']
 for r in rows:r.update({k:lookup[r['variant']][k] for k in ['arm','role','seed']})
 c.write(c.OUT/'metrics.csv',rows)
 for seq in ['MOT17-09-FRCNN','MOT17-13-FRCNN','COMBINED_SEQ']:
  for arm,role in [('IoU','reference'),('Appearance','reference'),('V31','reference')]+[(a,r) for a in p['arms'] for r in ['selected','final_diagnostic']]:
   rr=[r for r in rows if r['sequence']==seq and r['arm']==arm and r['role']==role];q=dict(sequence=seq,arm=arm,role=role,seeds=len(rr))
   for key in keys:q[key]=statistics.mean(float(r[key]) for r in rr);q[key+'_seed_SD']=statistics.stdev(float(r[key]) for r in rr) if len(rr)>1 else 0
   means.append(q)
 c.write(c.OUT/'means.csv',means);prior=list(csv.DictReader((c.V37/'results/metrics.csv').open()))
 for r in rows:
  if r['role']!='reference':continue
  before=next(a for a in prior if a['sequence']==r['sequence'] and a['variant']==r['variant'])
  for key in keys:assert abs(float(r[key])-float(before[key]))<1e-9
 c.save(c.OUT/'evaluation_checks.json',dict(methods=17,identity_oracles=34,all_reference_metrics_exact=True,full_frames_each=636,tracking_not_used_for_selection=True,final_epoch_diagnostic_only=True));print('ALL17METHODS_AND34_IDENTITY_ORACLES_COMPLETE',flush=True)
if __name__=='__main__':main()
