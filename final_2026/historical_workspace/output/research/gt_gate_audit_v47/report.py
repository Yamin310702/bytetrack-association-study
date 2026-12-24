import common as c
import json,csv,gzip,collections,statistics,html,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAMES={
'correct_source_match':('ID အဟောင်းနဲ့ correct box ကို ချိတ်နိုင်','Correct source match'),
'no_cached_box_iou05':('IoU ≥ 0.5 ဖြစ်သော cached box မရှိ','No cached support'),
'cached_support_ownership_unknown':('Box ရှိပေမယ့် GT owner မသေချာ','Support ownership unknown'),
'no_prior_source_anchor':('ယုံကြည်ရသော prior track anchor မရှိ','No prior source anchor'),
'multiple_latest_source_tracks':('နောက်ဆုံး source track တစ်ခုထက်ပို','Multiple source tracks'),
'source_identity_uncertain_or_drifted':('Source ID / gallery အထောက်အထား မသေချာ','Source identity uncertain'),
'source_expired_or_absent':('Source track သက်တမ်းကျော် သို့မဟုတ် မရှိတော့','Source expired/absent'),
'source_not_confirmed':('Source track မအတည်ပြုရသေး','Source not confirmed'),
'low_gap_scope_excludes_source':('Low-score recovery gap ခွင့်မပြု','Low-score gap excludes source'),
'iou_gate_excludes_clean_target':('Eligible correct box ကို IoU gate က ပယ်','IoU gate excludes target'),
'source_consumed_before_target_stage':('Source က အစောပိုင်း stage မှာ အခြား box ယူပြီး','Source used in earlier stage'),
'target_consumed_before_source_stage':('Target box ကို အခြား track အရင်ယူပြီး','Target used in earlier stage'),
'no_actual_target_edge_other':('Potential edge ရှိပေမယ့် actual stage edge မရှိ','Other unavailable actual edge'),
'appearance_unavailable_on_target_edges':('Target အတွက် appearance feature မရ','Appearance unavailable'),
'nonpositive_target_reward':('Target reward ≤ 0 ကြောင့် မရွေး','Target reward nonpositive'),
'ranking_prefers_other_GT':('တခြားလူရဲ့ candidate score ပိုမြင့်ပြီး ရွေး','Ranking favors other GT'),
'assignment_competition_other_GT':('Global assignment ပြိုင်ဆိုင်မှုနဲ့ တခြားလူကိုချိတ်','Assignment competition: other GT'),
'selected_ambiguous_detection':('Owner မသေချာသော detection ကို ရွေး','Selected ambiguous detection'),
'assignment_competition_unmatched':('Positive target edge ရှိပေမယ့် assignment မှာ မချိတ်','Assignment competition: unmatched')}

def main():
 p=c.verify();complete=json.loads((c.OUT/'audit_complete.json').read_text());assert complete['runs']==15
 for f,h in complete['audit_code'].items():assert c.sha(f)==h
 runs=[];checks=[];cases=[]
 for e in p['inputs']:
  for m in p['models']:
   key=f'{e["sequence"]}_s{m["seed"]}';r=json.loads((c.OUT/'runs'/f'{key}.json').read_text());check=json.loads((c.OUT/'checks'/f'{key}.json').read_text());assert all(check[k] for k in ['complete','observer_observations_byte_exact','observer_numeric_outputs_byte_exact','archived_reference_exact','model_tensor_unchanged']);assert sum(r['categories'].values())==r['gt_observations'];assert r['gate_denominator']-r['gate_pass']==r['categories'].get('iou_gate_excludes_clean_target',0);runs.append(r);checks.append(check);cases.extend(json.loads((c.OUT/'cases'/f'{key}.json').read_text()))
 cats=list(NAMES);seeds=[m['seed'] for m in p['models']];phases=['train_development_full','validation_development_half'];rows=[]
 for r in runs:
  rows.append(dict(phase=r['phase'],sequence=r['sequence'],seed=r['seed'],frames=r['frames'],GT_observations=r['gt_observations'],gate_eligible_clean_contexts=r['gate_denominator'],gate_pass=r['gate_pass'],gate_excluded=r['gate_denominator']-r['gate_pass'],gate_excluded_pct=100*(r['gate_denominator']-r['gate_pass'])/r['gate_denominator'] if r['gate_denominator'] else 0,**r['categories']))
 allfields=[]
 for r in rows:
  for k in r:
   if k not in allfields:allfields.append(k)
 c.write(c.OUT/'per_scene_seed.csv',[{k:r.get(k,0) for k in allfields} for r in rows])
 phase_rows=[];summary={};cat_rows=[]
 for ph in phases:
  byseed=[]
  for seed in seeds:
   rr=[r for r in runs if r['phase']==ph and r['seed']==seed];cc=collections.Counter()
   for r in rr:cc.update(r['categories'])
   n=sum(r['gt_observations'] for r in rr);den=sum(r['gate_denominator'] for r in rr);passed=sum(r['gate_pass'] for r in rr);q=dict(phase=ph,seed=seed,frames=sum(r['frames'] for r in rr),GT_observations=n,gate_eligible_clean_contexts=den,gate_pass=passed,gate_excluded=den-passed,gate_excluded_pct=100*(den-passed)/den if den else 0)
   phase_rows.append(q);byseed.append(q)
   for cat in cats:cat_rows.append(dict(phase=ph,seed=seed,category=cat,count=cc.get(cat,0)))
  assert len({r['GT_observations'] for r in byseed})==1
  summary[ph]={k:statistics.mean(r[k] for r in byseed) for k in ['frames','GT_observations','gate_eligible_clean_contexts','gate_pass','gate_excluded','gate_excluded_pct']};summary[ph]['gate_rate_min']=min(r['gate_excluded_pct'] for r in byseed);summary[ph]['gate_rate_max']=max(r['gate_excluded_pct'] for r in byseed)
  summary[ph]['categories']={cat:statistics.mean(r['count'] for r in cat_rows if r['phase']==ph and r['category']==cat) for cat in cats}
 c.write(c.OUT/'phase_seed_summary.csv',phase_rows);c.write(c.OUT/'category_counts.csv',cat_rows)
 gb=['0','1','2-4','5-14','15-30','31+'];gaprows=[]
 for ph in phases:
  for bucket in gb:
   seedvalues=[]
   for seed in seeds:
    rr=[b for r in runs if r['phase']==ph and r['seed']==seed for b in r['buckets'] if b['kind']=='gap' and b['bucket']==bucket];den=sum(r.get('gate_denominator',0) for r in rr);exc=sum(r.get('iou_gate_excludes_clean_target',0) for r in rr);seedvalues.append(dict(phase=ph,seed=seed,missing_gap=bucket,GT_observations=sum(r['gt_observations'] for r in rr),gate_denominator=den,gate_excluded=exc,gate_excluded_pct=100*exc/den if den else None))
   gaprows.extend(seedvalues)
 c.write(c.OUT/'gap_summary.csv',gaprows)
 # Distinguish the large continuous-observation denominator from actual missing gaps.
 recovery_rows=[]
 for ph in phases:
  for subset,allowed in [('gap0',['0']),('gap1plus',['1','2-4','5-14','15-30','31+']),('gap1to4',['1','2-4']),('gap5plus',['5-14','15-30','31+'])]:
   perseed=[]
   for seed in seeds:
    rr=[r for r in gaprows if r['phase']==ph and r['seed']==seed and r['missing_gap'] in allowed];den=sum(r['gate_denominator'] for r in rr);exc=sum(r['gate_excluded'] for r in rr);perseed.append((den,exc,100*exc/den if den else None))
   den=statistics.mean(x[0] for x in perseed);exc=statistics.mean(x[1] for x in perseed);rates=[x[2] for x in perseed if x[2] is not None]
   recovery_rows.append(dict(phase=ph,subset=subset,mean_eligible_contexts=den,mean_gate_excluded=exc,ratio_of_mean_counts_pct=100*exc/den if den else None,mean_seed_rate_pct=statistics.mean(rates) if rates else None,min_seed_rate_pct=min(rates) if rates else None,max_seed_rate_pct=max(rates) if rates else None))
 c.write(c.OUT/'recovery_gate_summary.csv',recovery_rows)
 blocked=[];wrong_links=[]
 for r in runs:
  path=c.OUT/'records'/f'{r["sequence"]}_s{r["seed"]}.csv.gz'
  with gzip.open(path,'rt') as h:
   for x in csv.DictReader(h):
    if x['category']=='iou_gate_excludes_clean_target':blocked.append(x)
    if x['source_clean']=='True' and x['source_selected_owner'] and x['source_selected_owner']!=x['gt_id']:wrong_links.append(x)
 c.write(c.OUT/'gate_blocked_observations.csv',blocked)
 c.write(c.OUT/'wrong_identity_links.csv',wrong_links)
 # Consecutive-frame episodes are descriptive compression, not independent physical occlusions.
 groups=collections.defaultdict(list)
 for r in blocked:groups[(r['phase'],r['sequence'],r['seed'],r['gt_id'],r['source_track'])].append(r)
 episodes=[]
 for key,rr in groups.items():
  rr.sort(key=lambda r:int(r['local_frame']));parts=[]
  for x in rr:
   if not parts or int(x['local_frame'])!=int(parts[-1][-1]['local_frame'])+1:parts.append([])
   parts[-1].append(x)
  for v in parts:episodes.append(dict(phase=key[0],sequence=key[1],seed=key[2],GT=key[3],source_track=key[4],first_original_frame=v[0]['original_frame'],last_original_frame=v[-1]['original_frame'],observations=len(v),min_missing=min(int(x['missing_frames']) for x in v),max_missing=max(int(x['missing_frames']) for x in v)))
 c.write(c.OUT/'gate_episodes.csv',episodes)
 figures=c.OUT/'figures';figures.mkdir(exist_ok=True)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
 fig,ax=plt.subplots(figsize=(9,4.2));names=['04 / 05 / 11\nfull development scenes','09 / 13\nvalidation windows'];colors=['#4056B5','#CD775B']
 for j,ph in enumerate(phases):
  s=summary[ph];den=s['gate_eligible_clean_contexts'];passed=s['gate_pass'];exc=s['gate_excluded'];ax.barh(j,passed/den*100,color=colors[0],label='Gate passes' if j==0 else None);ax.barh(j,exc/den*100,left=passed/den*100,color=colors[1],label='Gate excludes correct target' if j==0 else None);ax.text(101,j,f'{exc:.1f} / {den:.1f}\n{exc/den*100:.2f}%',va='center',fontsize=10)
 ax.set_yticks([0,1],names);ax.invert_yaxis();ax.set_xlim(0,124);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Percentage of clean source + clean target + score/gap-eligible contexts');ax.set_title('Where the existing IoU gate blocks a correct candidate');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False);fig.text(.02,.01,'Mean counts over 3 frozen seeds. Gate pass is candidate access, not correct tracking.',fontsize=9);fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(figures/'gate_access.png',bbox_inches='tight');plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.6))
 for j,ph in enumerate(phases):
  rates=[];labels=[]
  for bucket in gb:
   rr=[r for r in gaprows if r['phase']==ph and r['missing_gap']==bucket];den=statistics.mean(x['gate_denominator'] for x in rr);exc=statistics.mean(x['gate_excluded'] for x in rr);rates.append(100*exc/den if den else np.nan);labels.append(den)
  ax.plot(range(len(gb)),rates,'o-',color=colors[j],label=names[j].replace('\n',' '))
  for k,(rate,den) in enumerate(zip(rates,labels)):
   if np.isfinite(rate):ax.annotate(f'n={den:.0f}',(k,rate),xytext=(0,9 if j==0 else -16),textcoords='offset points',ha='center',fontsize=8)
 ax.set_xticks(range(len(gb)),gb);ax.set_xlabel('Actual missing observation gap (frames)');ax.set_ylabel('Correct target excluded by IoU gate (%)');ax.set_ylim(-4,104);ax.set_title('Gate exclusions by gap; denominator shown as mean contexts');ax.legend(frameon=False,loc='upper left');ax.grid(axis='y',alpha=.2);fig.text(.02,.01,'Gap >4: low-score-only targets are ineligible and excluded from this denominator; high-score targets can remain.',fontsize=8);fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(figures/'gate_by_gap.png',bbox_inches='tight');plt.close(fig)
 # Choose visible examples from the first seed, avoiding repeats of the same scene/GT/source.
 available=[x for x in cases if x['record']['seed']==seeds[0] and x['record']['category']=='iou_gate_excludes_clean_target'];available.sort(key=lambda x:(-int(x['record']['missing_frames'] or 0),x['record']['sequence'],x['record']['original_frame']));chosen=[];seen=set()
 for phase in phases:
  pool=[x for x in available if x['record']['phase']==phase]
  for x in pool:
   key=(x['record']['sequence'],x['record']['gt_id'],x['record']['source_track'])
   if key in seen:continue
   chosen.append(x);seen.add(key)
   if sum(y['record']['phase']==phase for y in chosen)>=3:break
 example_rows=[]
 for i,x in enumerate(chosen):
  q=x['record'];inp=next(e for e in p['inputs'] if e['sequence']==q['sequence']);last=x['source_recent'][-1];prevpath=c.Path(inp['images'])/f'{last["original_frame"]:06d}.jpg';curpath=c.Path(inp['images'])/f'{q["original_frame"]:06d}.jpg'
  if not prevpath.exists() or not curpath.exists():continue
  im0=plt.imread(prevpath);im1=plt.imread(curpath);best=max(x['edges'],key=lambda z:z['predicted_iou']);target=next(a['box'] for a in x['target_boxes'] if a['index']==best['det_index']);pb=x['predicted_box'];gbb=x['GT_box'];sb=x['source_last_box'];fig,axes=plt.subplots(1,2,figsize=(10,4.8))
  for ax,im,boxes,title in [(axes[0],im0,[(sb,'#4056B5','Previous observation')],f'Previous observation: {last["original_frame"]}'),(axes[1],im1,[(gbb,'#13866E','Current GT'),(pb,'#B56C13','KF matching prediction'),(target,'#B64274','Clean cached target')],f'Current frame: {q["original_frame"]}')]:
   ax.imshow(im)
   for b,col,label in boxes:ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=col,linewidth=2,label=label))
   allb=np.array([b for b,col,label in boxes]);left=allb[:,:2].min(0);right=allb[:,2:].max(0);margin=max(30,float((right-left).max())*.25);ax.set_xlim(max(0,left[0]-margin),min(im.shape[1],right[0]+margin));ax.set_ylim(min(im.shape[0],right[1]+margin),max(0,left[1]-margin));ax.set_title(title);ax.axis('off');ax.legend(fontsize=8,loc='upper left',framealpha=.85)
  fig.suptitle(f'{q["sequence"]} | GT {q["gt_id"]} / source track {q["source_track"]} | missing gap {q["missing_frames"]}\nCorrect-target IoU {best["predicted_iou"]:.3f} < gate {best["minimum_iou"]:.2f}; cached score {best["score"]:.3f}',fontsize=11);fig.text(.02,.01,'Frozen-run diagnostic only. GT identity is a conservative IoU ownership proxy; no gate or tracker was changed.',fontsize=8);fig.tight_layout(rect=[0,.05,1,.88]);name=f'gate_case_{i+1:02d}.png';fig.savefig(figures/name,bbox_inches='tight');plt.close(fig);example_rows.append(dict(figure='figures/'+name,**q,edge=best))
 c.save(c.OUT/'examples.json',example_rows)
 final=dict(phases=summary,recovery_gate_subsets=recovery_rows,runs=15,unique_frames=3423,frame_runs=10269,all_controls_passed=True,no_training=True,no_tracker_change=True,GT_runtime=False,GT_diagnostic_identity_is_proxy=True,blocked_observations_across_repeated_seeds=len(blocked),blocked_episode_runs=len(episodes),unique_blocked_scene_gt_frame=len({(r['sequence'],r['gt_id'],r['original_frame']) for r in blocked}),verified_wrong_link_observations=len(wrong_links),not_official_FN_or_ID_metrics=True,not_causal_improvement=True,not_independent_test=True)
 c.save(c.OUT/'summary.json',final);c.save(c.OUT/'checks.json',dict(all_15_replays_match_archives=True,all_15_observer_numeric_outputs_byte_exact=True,all_model_tensors_unchanged=True,nonmutating_prediction_checks=sum(x['nonmutating_prediction_checks'] for x in checks),all_category_counts_reconcile=True,gate_denominator_minus_pass_equals_exclusions=True,all_hashes_verified=True,unit_tests=7,unique_frames=3423,frame_runs=10269))
 def fmt(x):return f'{x:,.1f}' if abs(x-round(x))>1e-8 else f'{x:,.0f}'
 def phase_name(ph):return '04/05/11 — development scenes အပြည့်' if ph==phases[0] else '09/13 — validation windows'
 top=''.join(f'<tr><td>{phase_name(ph)}</td><td>{fmt(summary[ph]["GT_observations"])}</td><td>{fmt(summary[ph]["gate_eligible_clean_contexts"])}</td><td>{fmt(summary[ph]["gate_excluded"])}</td><td>{summary[ph]["gate_excluded_pct"]:.2f}%</td></tr>' for ph in phases)
 recoveryhtml=''.join(f'<tr><td>{phase_name(r["phase"])}</td><td>{fmt(r["mean_eligible_contexts"])}</td><td>{fmt(r["mean_gate_excluded"])}</td><td>{r["ratio_of_mean_counts_pct"]:.2f}%</td><td>{r["min_seed_rate_pct"]:.1f}–{r["max_seed_rate_pct"]:.1f}%</td></tr>' for r in recovery_rows if r['subset']=='gap1plus')
 cathtml=''.join(f'<tr><td>{html.escape(NAMES[cat][0])}<br><small>{cat}</small></td>'+''.join(f'<td>{fmt(summary[ph]["categories"][cat])}</td>' for ph in phases)+'</tr>' for cat in cats if any(summary[ph]['categories'][cat] for ph in phases))
 examhtml=''.join(f'<figure><img src="{r["figure"]}"><figcaption>{html.escape(r["sequence"])} / GT {r["gt_id"]} / original frame {r["original_frame"]} — Gate ပယ်ခံရပုံ၊ intervention မဟုတ်ပါ။</figcaption></figure>' for r in example_rows)
 rates=' / '.join(f'{phase_name(ph)}: {summary[ph]["gate_excluded_pct"]:.2f}%' for ph in phases)
 text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GT Gate Audit — V31/K4</title><style>body{{font-family:system-ui,"Noto Sans Myanmar",sans-serif;color:#24345b;background:#fffaf1;margin:0}}main{{max-width:1080px;margin:auto;padding:32px 24px}}h1,h2{{line-height:1.4}}p,li,td{{line-height:1.9}}h2{{margin-top:38px;color:#126d70}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border-bottom:1px solid #d7dce5;padding:12px;text-align:left;vertical-align:top}}th{{background:#e9edff}}small{{color:#657087;overflow-wrap:anywhere}}img{{width:100%;height:auto}}figure{{margin:24px 0}}.num{{font-variant-numeric:tabular-nums}}a{{color:#304db1}}.scroll{{overflow-x:auto}}code{{overflow-wrap:anywhere}}</style><main>
<h1>အဆင့် ၁ — GT Gate Audit</h1><p>2026-12-08 · Frozen V31/K4 · Scene 5 ခု၊ unique frames 3,423 ခု၊ seeds 3 ခု။ Training သို့မဟုတ် gate ပြောင်းလဲမှု မလုပ်ထားပါ။</p>
<h2>ဘာကို တွက်ထားသလဲ?</h2><p>Correct cached box ရှိပြီး ယခင် ID ကို ယုံကြည်ရသော source အဖြစ် သတ်မှတ်နိုင်သည့်အခါ၊ လက်ရှိ IoU gate ကြောင့် matching candidate အဖြစ် ဝင်ခွင့်မရတာကို စစ်ထားပါတယ်။ Source state၊ score/gap eligibility၊ gate၊ actual reward နဲ့ stage/assignment ပြိုင်ဆိုင်မှုကို ခွဲထားပါတယ်။</p>
<p><strong>ဒီ audit ရဲ့ category တွေက TrackEval FN အရေအတွက် မဟုတ်ပါဘူး။</strong> Frame တိုင်းမှာရှိတဲ့ valid GT pedestrian observations ကို သီးခြား diagnostic အဖြစ် ခွဲထားတာပါ။ တူညီတဲ့ scene တွေကို seeds သုံးခုပြန် run ထားလို့ independent data သုံးဆမတိုးပါဘူး။</p>
<h2>အဓိကရလဒ် — seed သုံးခု ပျမ်းမျှအရေအတွက်</h2><div class="scroll"><table><tr><th>Scope</th><th>GT observations</th><th>Gate စစ်နိုင်သော clean contexts</th><th>IoU gate က ပယ်</th><th>ပယ်ခံရနှုန်း</th></tr>{top}</table></div>
<p>ပယ်ခံရနှုန်း = seed တစ်ခုစီ၏ excluded / eligible-clean-contexts ကိုတွက်ပြီး seeds သုံးခု ပျမ်းမျှယူထားခြင်း။ {html.escape(rates)}။ Gate denominator ထဲမှာ correct box၊ clean prior identity၊ retained confirmed source နဲ့ score/gap eligibility လိုပါတယ်။</p>
<figure><img src="figures/gate_access.png"><figcaption>Gate ကျော်တာက candidate ကို စဉ်းစားခွင့်ရခြင်းသာ ဖြစ်ပြီး ID မှန်မှန်ချိတ်ပြီးပြီလို့ မဆိုလိုပါဘူး။</figcaption></figure>
<h2>လူမတွေ့ခဲ့တဲ့ gap ရှိသော contexts ကို သီးခြားကြည့်ရင်</h2><div class="scroll"><table><tr><th>Scope / gap ≥ 1</th><th>Eligible contexts ပျမ်းမျှ</th><th>Gate ပယ် ပျမ်းမျှ</th><th>ပျမ်းမျှအရေအတွက်နှစ်ခု၏ အချိုး</th><th>Seed တစ်ခုချင်းနှုန်း အနိမ့်–အမြင့်</th></tr>{recoveryhtml}</table></div><p>ဒီအုပ်စုမှာ gate ပယ်ခံရနှုန်း ပိုများပေမယ့် denominator က သေးပါတယ်။ အဲဒီနှုန်းကို FN အားလုံးရဲ့ ရာခိုင်နှုန်း သို့မဟုတ် gate ချဲ့လိုက်ရင် ရမယ့် improvement အဖြစ် မယူပါနဲ့။ Repeated frames ပါနိုင်ပြီး independent return events မဟုတ်ပါ။</p>
<h2>Gap အလိုက်</h2><figure><img src="figures/gate_by_gap.png"></figure><p>Gap က actual tracker missing observations ဖြစ်ပြီး လူတကယ်ကွယ်နေချိန်ကို အတည်ပြုတိုင်းတာထားတာ မဟုတ်ပါဘူး။ Gap &gt; 4 မှာ low-score-only targets ကို recovery scope ကပိတ်ထားလို့ gate denominator မပါပါ။ High-score targets ကတော့ source retention အတွင်းရှိရင် ပါနိုင်ပါတယ်။</p>
<h2>Category တစ်ခုချင်း — seed ပျမ်းမျှ</h2><div class="scroll"><table><tr><th>Diagnostic category</th><th>04/05/11 full scenes</th><th>09/13 validation windows</th></tr>{cathtml}</table></div><p>Category က အစောဆုံး constraint ကို ဦးစားပေးခွဲတာဖြစ်လို့ wrong-person link ကို တချို့ gate/score categories ထဲမှာပါ တွေ့နိုင်ပါတယ်။ Category အမည်တစ်ခု၏ count ကို error အမျိုးအစားအားလုံး၏ စုစုပေါင်းအဖြစ် မယူပါနဲ့။ Independent flag ဖြင့် known wrong-owner links {len(wrong_links)} observation-runs ကိုလည်း သီးခြားသိမ်းထားပါတယ်။ ဒါက official IDSW count မဟုတ်ပါ။</p>
<h2>ပုံနဲ့စစ်နိုင်သော Gate cases</h2><p>ပထမ seed မှ case အနည်းငယ်ကို ရွေးပြထားပါတယ်။ ဥပမာပုံတစ်ခုက overall improvement သက်သေ မဟုတ်ပါဘူး။</p>{examhtml}
<h2>ဘယ်လိုဖတ်သင့်သလဲ?</h2><ul><li>Cached box မရှိခြင်းမှာ score floor 0.10၊ NMS၊ localization နဲ့ detector limitations ပါနိုင်ပြီး ဒီ cache တစ်ခုတည်းနဲ့ မခွဲနိုင်ပါ။</li><li>GT owner ကို IoU ≥ 0.5၊ unique marked pedestrian နဲ့ mixed-crop/ignored overlap checks သုံးပြီး သတ်မှတ်ထားပါတယ်။ Semantic identity သို့မဟုတ် physical occlusion proof မဟုတ်ပါ။ မသေချာသော case ကို wrong-person label မအတင်းပေးပါ။</li><li>Source တစ်ခုရွေးရာမှာ current frame မတိုင်မီ observations ကနေ anchor လုပ်ပြီး နောက်ဆုံး verified source ကို သုံးပါတယ်။ Global IDF1 identity mapping မဟုတ်ပါ။</li><li>04/05/11 full scenes ထဲမှာ မူလ training windows အပြင် ယခင်ကစစ်ပြီးသား collection frames ပါပါတယ်။ Development audit ဖြစ်ပြီး independent test မဟုတ်ပါ။</li><li>Gate ကပယ်သည့် context အားလုံးကို gate ချဲ့ရုံနဲ့ ပြန်ကယ်နိုင်မယ်လို့ မဆိုလိုပါ။ Wrong rivals၊ assignment နဲ့ score တွေကို နောက်အဆင့်မှာ controlled experiment နဲ့စစ်ရပါမယ်။</li></ul>
<h2>Verification</h2><p>Run 15 ခုလုံး archived reference နဲ့ တူပါတယ်။ Audit observer ပါ/မပါ numerical output က byte-exact တူပြီး model weights မပြောင်းပါ။ Category စုစုပေါင်းနဲ့ denominator တွေ reconcile ဖြစ်ပါတယ်။ GT ကို tracker/scorer input မထည့်ပါ။</p>
<h2>ပြန်စစ်နိုင်သော files</h2><ul><li><a href="per_scene_seed.csv">Scene / seed summary CSV</a></li><li><a href="category_counts.csv">Category counts CSV</a></li><li><a href="gap_summary.csv">Gap summary CSV</a></li><li><a href="gate_blocked_observations.csv">Gate-blocked observations CSV</a></li><li><a href="gate_episodes.csv">Consecutive-frame gate episodes CSV</a></li><li><a href="checks.json">Verification checks</a> / <a href="plan.json">Frozen audit plan</a> / <a href="summary.json">Summary</a></li></ul>
</main></html>'''
 (c.OUT/'report_my.html').write_text(text);print(json.dumps(final,ensure_ascii=False,indent=2));print('REPORT COMPLETE',c.OUT/'report_my.html',flush=True)
if __name__=='__main__':main()
