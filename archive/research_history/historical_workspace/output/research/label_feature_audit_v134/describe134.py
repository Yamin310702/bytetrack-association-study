"""Descriptive results only; no label, tracker, threshold or checkpoint changes."""
import common134 as c
import pickle,collections,csv,json
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=c.verify();allr=pickle.load(open(c.OUT/'natural_audit.pkl','rb'));rr=[r for r in allr if r['view']=='extended'];pp=pickle.load(open(c.OUT/'probe_audit.pkl','rb'));eligible=[r for r in rr if r['allowed']];long=[r for r in eligible if r['long_gap']];known=[r for r in long if r['label']>=0]
 def cnt(rows):return dict(collections.Counter(r['category'] for r in rows))
 summary=dict(unique_natural_queries=len({r['case'] for r in rr}),extended_edges=len(rr),eligible_edges=len(eligible),structural_edges=len(rr)-len(eligible),eligible_categories=cnt(eligible),long_edges=len(long),long_categories=cnt(long),unique_long_positive_queries=len({r['case'] for r in long if r['label']==1}),long_positive_scene_GT_keys=len({(r['scene'],r['target_GT']) for r in long if r['label']==1}),long_positive_videos=len({r['scene'] for r in long if r['label']==1}),labels_recomputed=sum(x['labels_and_reasons_checked'] for x in json.loads((c.OUT/'label_audit.json').read_text())['checks']),mismatches=0)
 sameprior=[r for r in eligible if r['category']=='same_person_wrong_prior'];c.write(c.OUT/'same_person_wrong_prior.csv',[{k:v for k,v in r.items() if k not in ['context','source','high_refs','new_refs']} for r in sameprior])
 # Exact shared features across opposed ORIGINAL supervision, with no rounding.
 collisions=[]
 for domain,rows in [('natural',known),('probe',[r for r in pp if r['allowed'] and r['long_gap'] and r['label']>=0]),('combined',known+[r for r in pp if r['allowed'] and r['long_gap'] and r['label']>=0])]:
  for dim in [26,38,64]:
   groups=collections.defaultdict(set)
   for r in rows:groups[np.asarray(r['context'][:dim],dtype=np.float32).tobytes()].add(r['label'])
   collisions.append(dict(domain=domain,dimensions=dim,edges=len(rows),feature_vectors=len(groups),opposite_label_identical_vectors=sum(len(v)>1 for v in groups.values())))
 c.write(c.OUT/'exact_feature_collisions.csv',collisions)
 # Probe selected negatives can be physically different OR have mixed anchors/tail.
 probestat=dict(queries=len({r['case'] for r in pp}),selected_positive_edges=sum(r['label']==1 for r in pp),selected_negative_edges=sum(r['label']==0 for r in pp),selected_negative_anchor_different=sum(r['label']==0 and r['anchor_wrong_person'] for r in pp),selected_negative_anchor_same=sum(r['label']==0 and r['anchor_same_person'] for r in pp),selected_negative_anchor_unknown=sum(r['label']==0 and not r['anchor_wrong_person'] and not r['anchor_same_person'] for r in pp),unselected_known_semantic_edges=sum(r['masked_known_by_selection'] for r in pp),unselected_unknown_anchor_edges=sum(r['label']<0 and r['reason']=='unknown_anchor_identity' for r in pp),long_selected_positives=sum(r['label']==1 and r['long_gap'] for r in pp))
 c.save(c.OUT/'descriptive_summary.json',dict(natural=summary,probe=probestat,collisions=collisions))
 # Existing trained-model score distributions: original held prefixes; seeds separate.
 idx={(r['scene'],r['frame'],r['new_ID'],r['old_ID']):r for r in rr};score=[]
 for s in csv.DictReader(open(c.parent.OUT/'candidate_scores.csv')):
  r=idx[s['scene'],int(s['frame']),int(s['new_ID']),int(s['old_ID'])]
  if not r['allowed'] or not r['long_gap']:continue
  score.append(dict(mode=s['mode'],seed=int(s['seed']),scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],old_ID=r['old_ID'],edge=r['edge'],category=r['category'],label=r['label'],anchor_wrong_person=r['anchor_wrong_person'],score=float(s['adjusted_advantage']),accepted=s['accepted']=='True'))
 c.write(c.OUT/'existing_model_long_scores.csv',score);sm=[]
 for (mode,seed) in sorted({(r['mode'],r['seed']) for r in score}):
  ss=[r for r in score if (r['mode'],r['seed'])==(mode,seed) and (r['label']==1 or r['anchor_wrong_person'])];y=np.array([int(r['label']==1) for r in ss]);v=np.array([r['score'] for r in ss]);both=len(set(y))==2
  sm.append(dict(mode=mode,seed=seed,positive_edges=int(y.sum()),wrong_person_edges=int((y==0).sum()),ROC_AUC=float(roc_auc_score(y,v)) if both else None,AP=float(average_precision_score(y,v)) if both else None,positive_score_range=[float(x) for x in [v[y==1].min(),v[y==1].max()]] if y.sum() else None,wrong_score_range=[float(x) for x in [v[y==0].min(),v[y==0].max()]] if (y==0).sum() else None))
 c.save(c.OUT/'existing_score_summary.json',sm)
 # Raw feature summaries preserve natural unit meanings; no chosen cutoff.
 features={2:'EMA minimum cosine',8:'Predicted IoU',14:'Log height ratio',15:'Gap seconds',20:'Current detector score',42:'History last score',54:'History overlap maximum',55:'History overlap mean',57:'Other-source margin',59:'Other-query margin'}
 quant=[]
 for cat in ['strict_correct','same_person_wrong_prior','source_conflict_same_anchor','wrong_person_clean','wrong_person_conflicted']:
  rows=[r for r in long if r['category']==cat]
  for i,name in features.items():
   a=np.array([r['context'][i] for r in rows]);q=np.quantile(a,[0,.25,.5,.75,1]) if len(a) else [None]*5;quant.append(dict(category=cat,feature=name,index=i,n=len(a),minimum=q[0],q25=q[1],median=q[2],q75=q[3],maximum=q[4]))
 c.write(c.OUT/'feature_quantiles.csv',quant)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.dpi':180})
 colors={'strict_correct':'#087e8b','wrong_person_clean':'#d65863','wrong_person_conflicted':'#a7354b','same_person_wrong_prior':'#e7a745','source_conflict_same_anchor':'#8a63a9','identity_unknown':'#c9cfd6'}
 cats=['strict_correct','wrong_person_clean','wrong_person_conflicted','same_person_wrong_prior','source_conflict_same_anchor','identity_unknown'];labels=['Verified correct prior','Wrong person: clean source','Wrong person: conflicted source','Same person: wrong prior ID','Same anchor: conflicted source','Identity unknown (not negative)'];co=collections.Counter(r['category'] for r in long)
 fig,ax=plt.subplots(figsize=(9.4,3.5));ax.barh(range(len(cats)),[co[k] for k in cats],color=[colors[k] for k in cats]);ax.set_yticks(range(len(cats)),labels);ax.invert_yaxis();ax.set_xscale('symlog',linthresh=20);ax.set_xlabel('Candidate edges (symlog scale; exact counts shown)');ax.set_title('Natural long-gap labels: >1 s and <=2 s')
 for i,k in enumerate(cats):ax.text(co[k]+2,i,str(co[k]),va='center',fontsize=11)
 fig.tight_layout();fig.savefig(c.H/'label_counts.png');plt.close(fig)
 metrics=json.loads((c.OUT/'diagnostic_metrics.json').read_text());fig,axes=plt.subplots(1,2,figsize=(10,3.5));tasks=['strict_long_vs_wrong_person','same_person_prior_long'];titles=['Correct prior vs wrong person\n13 positives / 304 negatives','Correct prior vs same-person wrong prior\n13 positives / 8 negatives']
 for ax,task,title in zip(axes,tasks,titles):
  for fam,color,offset in [('linear','#087e8b',-.18),('RBF','#e7a745',.18)]:
   mm=[next(m for m in metrics if m['task']==task and m['domain']=='natural' and m['features']==f and m['family']==fam) for f in ['legacy38','current64','effective82']];vals=[m['ROC_AUC'] for m in mm];ax.bar(np.arange(3)+offset,vals,.34,label=fam,color=color)
   for x,y in zip(np.arange(3)+offset,vals):ax.text(x,y+.015,f'{y:.3f}',ha='center',fontsize=9)
  ax.axhline(.5,color='#888',ls='--',lw=1);ax.set_xticks(range(3),['First 38','Current 64','64 + source 18']);ax.set_ylim(0,1.08);ax.set_title(title,fontsize=11);ax.set_ylabel('OOF ROC-AUC');ax.legend(frameon=False,fontsize=9,loc='lower left')
 fig.tight_layout();fig.savefig(c.H/'feature_auc.png');plt.close(fig)
 # Show actual OOF linear current64 distributions, including overlap rather than AUC alone.
 preds=list(csv.DictReader(open(c.OUT/'diagnostic_predictions.csv')));fig,axes=plt.subplots(1,2,figsize=(10,3.0))
 for ax,task,title in zip(axes,tasks,['Correct prior vs wrong person','Correct prior vs same-person wrong prior']):
  rows=[r for r in preds if r['task']==task and r['domain']=='natural' and r['features']=='current64' and r['family']=='linear'];rng=np.random.default_rng(134)
  for y,color,lab in [(0,'#d65863','Negative'),(1,'#087e8b','Correct prior')]:
   a=np.array([float(r['score']) for r in rows if int(r['label'])==y]);ax.scatter(a,y+rng.uniform(-.12,.12,len(a)),s=16,alpha=.6,color=color,label=f'{lab} (n={len(a)})');ax.boxplot(a,positions=[y],vert=False,widths=.20,showfliers=False,manage_ticks=False,boxprops={'color':color},medianprops={'color':'black'})
  ax.set_yticks([0,1],['Negative','Correct']);ax.set_xlabel('Held-video diagnostic score (higher = correct)');ax.set_title(title,fontsize=11);ax.set_ylim(-.5,1.5)
 fig.tight_layout();fig.savefig(c.H/'score_overlap.png');plt.close(fig)
 c.save(c.OUT/'descriptive_complete.json',dict(no_threshold_selected=True,tracker_unchanged=True,original_label_semantics_preserved=True))
 print(json.dumps(dict(natural=summary,probe=probestat,existing_scores=sm),indent=2))
if __name__=='__main__':main()
