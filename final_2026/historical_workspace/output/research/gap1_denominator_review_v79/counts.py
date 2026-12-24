import boot as b
import json,collections
def key(r):return (r['sequence'],r['original_frame'],r['GT'])
def main():
 p=b.verify();rr=b.records();bins=['0','1','2-4','5-14','15-30','31+'];per=[];pooled=[];occlusion=[];unique_overall=[]
 for phase in ['selection04_05_11','comparison09_13']:
  for gap in bins:
   qq=[r for r in rr if r['phase']==phase and r['gap_bucket']==gap and r['gate_denominator']];sets={s:{key(r) for r in qq if r['seed']==s} for s in p['seeds']};blocked={s:{key(r) for r in qq if r['seed']==s and r['IoU_gate_blocked']} for s in p['seeds']}
   for s in p['seeds']:per.append(dict(phase=phase,gap=gap,seed=s,eligible=len(sets[s]),blocked=len(blocked[s]),blocked_pct=100*len(blocked[s])/len(sets[s]) if sets[s] else None))
   pooled.append(dict(phase=phase,gap=gap,pooled_eligible=len(qq),pooled_blocked=sum(r['IoU_gate_blocked'] for r in qq),unique_eligible_events=len(set.union(*sets.values())),unique_blocked_any_seed=len(set.union(*blocked.values())),eligible_all3seeds=len(set.intersection(*sets.values())),blocked_all3seeds=len(set.intersection(*blocked.values()))))
  eligible=[r for r in rr if r['phase']==phase and r['gate_denominator']];unique_overall.append(dict(phase=phase,unique_eligible_events_overall=len({key(r) for r in eligible}),sum_bin_unique_events=sum(r['unique_eligible_events'] for r in pooled if r['phase']==phase),note='The same scene/frame/GT may change gap bin across seeds; bin unique totals need not equal global unique.'))
  oc=[r for r in rr if r['phase']==phase and r['visibility_return_gap'] is not None];excluded=[r for r in oc if not r['gate_denominator']]
  for seed in [None]+p['seeds']:
   zz=oc if seed is None else [r for r in oc if r['seed']==seed];xx=[r for r in zz if not r['gate_denominator']];groups=collections.Counter(r['category'] for r in xx);assert sum(groups.values())==len(xx);occlusion.append(dict(phase=phase,seed='POOLED' if seed is None else seed,episodes=len(zz),unique_episodes=len({key(r) for r in zz}),eligible=sum(r['gate_denominator'] for r in zz),eligible_unique=len({key(r) for r in zz if r['gate_denominator']}),blocked=sum(r['IoU_gate_blocked'] for r in zz),blocked_unique=len({key(r) for r in zz if r['IoU_gate_blocked']}),excluded=len(xx),exclusions=dict(groups)))
 scores=b.read(b.V78/'results/validation_scores.csv');precision=[]
 for arm in ['V76','temporal','context']:
  for s in p['seeds']:
   zz=[r for r in scores if r['arm']==arm and r['model_seed']==str(s) and r['checkpoint']=='minimum_BCE'];aa=[r for r in zz if r['accepted']=='True'];safe=sum(r['safe_label']=='1' for r in aa);negative=sum(r['safe_label']=='0' for r in aa);unknown=sum(r['safe_label']=='-1' for r in aa);precision.append(dict(arm=arm,model_seed=s,checkpoint='minimum_BCE_diagnostic_only',accepted_total=len(aa),accepted_safe=safe,accepted_negative=negative,accepted_unknown=unknown,safe_precision_among_known=safe/(safe+negative) if safe+negative else None,safe_recall=safe/sum(r['safe_label']=='1' for r in zz),negative_acceptance=negative/sum(r['safe_label']=='0' for r in zz),known_defer_risk_accepted=sum(r['risk_label']=='1' for r in aa)))
 versions=[];vp=json.loads((b.ROOT/'rejection_preservation_v71/results/plan.json').read_text())
 for s in p['seeds']:versions.append(dict(seed=s,detector_path=next(r['path'] for r in vp['detectors'] if r['seed']==s),detector_sha256=next(r['sha256'] for r in vp['detectors'] if r['seed']==s),V71_model_path=next(r['path'] for r in p['models'] if r['seed']==s),V71_model_sha256=b.sha(next(r['path'] for r in p['models'] if r['seed']==s)),meaning='Paired trained-detector and trained-tracker variant; no stochastic resampling at inference.'))
 b.write(b.OUT/'per_seed_gap_rates.csv',per);b.write(b.OUT/'pooled_unique_counts.csv',pooled);b.write(b.OUT/'occlusion_exclusions.csv',[dict(**{k:v for k,v in r.items() if k!='exclusions'},exclusions=json.dumps(r['exclusions'])) for r in occlusion]);b.write(b.OUT/'accepted_precision.csv',precision);b.save(b.OUT/'counts.json',dict(per_seed=per,pooled_unique=pooled,global_unique=unique_overall,occlusion=occlusion,precision=precision,seed_model_versions=versions));print(json.dumps(dict(unique=pooled,occlusion=occlusion),indent=2))
if __name__=='__main__':main()
