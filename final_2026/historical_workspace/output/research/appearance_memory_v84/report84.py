"""Descriptive analysis after locked training/evaluation; never selects a checkpoint."""
import bootstrap84 as c
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
read=lambda f:list(csv.DictReader(f.open()))
NUM=['IDF1','HOTA','FP','FN','IDSW','Frag']
COL=['#75858e','#cf995b','#127e79']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold'})
def savefig(f,name):f.savefig(c.OUT/name,dpi=180,bbox_inches='tight');plt.close(f)
def main():
 p=c.verify();rr=read(c.OUT/'tracking/validation/combined_metrics.csv');metrics={r['variant']:{k:float(r[k]) for k in NUM} for r in rr};base=metrics['V82'];summaries=[]
 for seed in p['branch_seeds']:
  for mode in ['single','memory8']:summaries.append(json.loads((c.OUT/'models'/mode/f's{seed}'/'summary.json').read_text()))
 family=[]
 for mode in ['single','memory8']:
  xx=[metrics[f'{mode}_s{s}'] for s in p['branch_seeds']]
  for k in NUM:family.append(dict(family=mode,metric=k,mean=np.mean([r[k] for r in xx]),minimum=min(r[k] for r in xx),maximum=max(r[k] for r in xx),V82=base[k]))
 c.write(c.OUT/'family_metrics.csv',family)
 # Three initialization seeds share the same videos and detector: range is NOT a confidence interval.
 f,aa=plt.subplots(2,3,figsize=(12.5,6.2))
 for ax,k in zip(aa.flat,NUM):
  vals=[[base[k]]]+[[metrics[f'{m}_s{s}'][k] for s in p['branch_seeds']] for m in ['single','memory8']]
  means=[np.mean(v) for v in vals];ax.bar(range(3),means,color=COL,width=.65,alpha=.85)
  for j,v in enumerate(vals):ax.scatter(np.full(len(v),j)+np.linspace(-.09,.09,len(v)),v,s=24,color='#163c4d',zorder=4)
  for j,y in enumerate(means):ax.text(j,y,f'{y:,.3f}' if k in ['IDF1','HOTA'] else f'{y:,.1f}',ha='center',va='bottom',fontsize=9)
  ax.set_xticks(range(3),['V82','Last only','Memory 8']);ax.set_title(k+('  ↑' if k in ['IDF1','HOTA'] else '  ↓'));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
  if k in ['IDF1','HOTA']:ax.set_ylim(min(min(v) for v in vals)-.7,max(max(v) for v in vals)+1)
  else:ax.set_ylim(0,max(max(v) for v in vals)*1.2)
 f.suptitle('Fixed V82 detector + motion | same development suffixes',fontsize=14);f.tight_layout();savefig(f,'tracking_comparison.png')
 f,aa=plt.subplots(1,3,figsize=(12,3.4))
 for ax,seed in zip(aa,p['branch_seeds']):
  for mode,color in zip(['single','memory8'],COL[1:]):
   rows=read(c.OUT/'models'/mode/f's{seed}'/'epochs.csv');ax.plot([int(r['epoch']) for r in rows],[float(r['validation_BCE']) for r in rows],color=color,label=mode)
   d=next(d for d in summaries if d['mode']==mode and d['seed']==seed);ax.scatter([d['selected_epoch']],[d['selected_validation']['BCE']],color=color,zorder=4)
  ax.set_title(f'Initialization {seed}');ax.set_xlabel('Epoch');ax.set_ylabel('Prefix selection BCE ↓');ax.grid(alpha=.15);ax.legend(fontsize=8)
 f.tight_layout();savefig(f,'training_curves.png')
 eps=read(c.OUT/'occlusion_episodes.csv');by={(r['method'],r['episode']):r for r in eps};keys=[r['episode'] for r in eps if r['method']=='V82'];cohorts=[]
 for seed in p['branch_seeds']:
  names=['V82',f'single_s{seed}',f'memory8_s{seed}']
  for subset in ['ALL_GT_episodes','baseline_missed_subset']:
   common=[k for k in keys if all(by[m,k]['old_ID']!='' for m in names) and (subset=='ALL_GT_episodes' or by['V82',k]['baseline_missed_during_low_visibility']=='True')]
   for m in names:
    selected=[by[m,k] for k in common];cohorts.append(dict(seed=seed,subset=subset,method=m,N=len(common),safe=sum(r['safe_same']=='True' for r in selected),handoffs=sum(r['old_ID_handoff']=='True' for r in selected)))
 c.write(c.OUT/'three_way_common_anchor.csv',cohorts)
 f,aa=plt.subplots(1,3,figsize=(12,3.5))
 for ax,seed in zip(aa,p['branch_seeds']):
  rows=[r for r in cohorts if r['seed']==seed and r['subset']=='ALL_GT_episodes'];n=rows[0]['N'];ys=[100*r['safe']/n if n else 0 for r in rows];ax.bar(range(3),ys,color=COL)
  for i,r in enumerate(rows):ax.text(i,ys[i]+1,f"{r['safe']}/{n}",ha='center')
  ax.set_xticks(range(3),['V82','Last only','Memory 8']);ax.set_ylim(0,105);ax.set_title(f'Initialization {seed}');ax.set_ylabel('Safe same-ID return (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 f.suptitle('Within-seed common pre-occlusion anchors; first match within 5 return frames',fontsize=12);f.tight_layout();savefig(f,'occlusion_recovery.png')
 paired=read(c.OUT/'paired_recovery.csv');decisions=[]
 for seed in p['branch_seeds']:
  m=f'memory8_s{seed}';r=next(r for r in paired if r['method']==m and r['subset']=='ALL_GT_episodes');a=metrics[m]
  fails=[k for k in ['FP','FN','IDSW','Frag'] if a[k]>base[k]]+[k for k in ['IDF1','HOTA'] if a[k]<base[k]]
  if int(r['candidate_safe'])<int(r['V82_safe']):fails.append('safe_recovery')
  decisions.append(dict(seed=seed,method=m,meets_predeclared_safety_conditions=not fails,failed_conditions=fails,tracking_deltas={k:a[k]-base[k] for k in NUM},paired_common_anchor=int(r['common_anchor_episodes']),safe_before=int(r['V82_safe']),safe_after=int(r['candidate_safe']),improved=int(r['improved']),regressed=int(r['regressed'])))
 c.save(c.OUT/'summary.json',dict(V82=base,metrics=metrics,models=summaries,decisions=decisions,all_three_safe=all(r['meets_predeclared_safety_conditions'] for r in decisions),detector_and_motion_frozen=True,no_independent_test=True,seed_range_not_confidence_interval=True,three_way_common_anchors=cohorts))
 print(json.dumps({'metrics':metrics,'decisions':decisions},indent=2))
if __name__=='__main__':main()
