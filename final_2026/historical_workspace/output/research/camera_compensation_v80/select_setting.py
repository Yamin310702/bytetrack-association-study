import boot as b
import json,collections,statistics
KEYS=['FN','FP','IDSW','Frag','IDF1','HOTA']
def summarize(phase):
 rr=b.read(b.OUT/'tracking'/phase/'combined_metrics.csv');counts=b.read(b.OUT/f'candidate_counts_{phase}.csv');arms=list(dict.fromkeys(r['variant'].rsplit('_s',1)[0] for r in rr));out=[]
 for arm in arms:
  rows=[r for r in rr if r['variant'].startswith(arm+'_s')];cc=collections.Counter()
  for r in counts:
   if r['arm']!=arm:continue
   for k,v in r.items():
    if k not in ['phase','sequence','seed','arm','stage']:cc[k]+=int(v)
  known=cc['true_admitted_pairs']+cc['false_admitted_pairs'];out.append(dict(arm=arm,**{k:statistics.mean(float(r[k]) for r in rows) for k in KEYS},**dict(cc),false_candidate_rate=cc['false_admitted_pairs']/known if known else None,known_admitted_coverage=known/cc['all_admitted_pairs'] if cc['all_admitted_pairs'] else 0.,correct_pair_rejection_rate=cc['true_blocked_pairs']/cc['true_eligible_pairs'] if cc['true_eligible_pairs'] else None))
 return out,rr
def main():
 p=b.verify();b.time_check();rows,raw=summarize('validation');base=next(r for r in rows if r['arm']=='V71');flags=[]
 for r in rows:
  if r['arm']=='V71':continue
  each=[]
  for s in p['seeds']:
   a=next(z for z in raw if z['variant']==f"{r['arm']}_s{s}");old=next(z for z in raw if z['variant']==f'V71_s{s}');each.append(float(a['IDSW'])<=float(old['IDSW']))
  tests=dict(mean_FN_at_least1pct_lower=r['FN']<=.99*base['FN'],every_seed_IDSW_not_higher=all(each),mean_FP_not_higher=r['FP']<=base['FP'],mean_Frag_not_higher=r['Frag']<=base['Frag'],mean_IDF1_not_lower=r['IDF1']>=base['IDF1']-1e-9,mean_HOTA_not_lower=r['HOTA']>=base['HOTA']-1e-9,false_candidate_rate_not_higher=r['false_candidate_rate']<=base['false_candidate_rate']+1e-12,known_label_coverage_not_drop_over1pp=r['known_admitted_coverage']>=base['known_admitted_coverage']-.01);flags.append(dict(arm=r['arm'],eligible=all(tests.values()),checks=tests))
 eligible=[r for r in rows if any(f['arm']==r['arm'] and f['eligible'] for f in flags)];chosen=sorted(eligible,key=lambda r:(r['FN'],r['IDSW'],-r['IDF1'],0 if r['arm']=='gmc_q070' else 1))[0]['arm'] if eligible else None;selection=dict(selected=chosen,validation_only=True,flags=flags,means=rows,stop_date_KST='2026-12-15 18:00',status='selected_for_development_comparison' if chosen else 'stopped_future_work_no_clear_validation_benefit',no_more_settings=True,selected_before09_13_registration=True);b.save(b.OUT/'selection.json',selection);b.write(b.OUT/'validation_means.csv',rows);print(json.dumps(selection,indent=2));b.verify()
if __name__=='__main__':main()
