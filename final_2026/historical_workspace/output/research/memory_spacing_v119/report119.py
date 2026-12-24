import common119 as c
import json,csv
p=c.verify();O=c.OUT;D=c.H.parents[1]/'pdf';D.mkdir(exist_ok=True);a=json.loads((O/'analysis.json').read_text());cov=json.loads((O/'coverage_counts.json').read_text());dec=json.loads((O/'decision.json').read_text());rr=list(csv.DictReader((O/'tracking/train/combined_metrics.csv').open()));ix={r['variant']:r for r in rr};cases=json.loads((O/'positive_cases.json').read_text());special=json.loads((O/'source179_write_decisions.json').read_text());case=next(r for r in cases if r['scene']=='MOT17-13-FRCNN' and r['frame']==387);actions=json.loads((O/'train_actions.json').read_text());nativecase=[]
for seed in p['seeds']:
 row=dict(seed=seed,scene='MOT17-11-FRCNN',frame=105,new_ID=21,positive_source=18)
 for arm in [f'V95_s{seed}',f'control_s{seed}',f'spacing1_s{seed}']:
  selected=[z for z in actions if z['method']==arm and z['scene']==row['scene'] and z['frame']==105 and z['new_ID']==21];assert len(selected)==1 and selected[0]['old_ID']==18;row[arm]=18
 nativecase.append(row)
c.save(O/'new_native_positive_action_check.json',dict(rows=nativecase,all_three_methods_relink_to18_all_three_seeds=True,GT_target=13,fixed_safe_prior_label=1,not_new_recovery_from_memory=True))
def table(h,rows):return '<table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
def page(i,title,body):return f'<section><header>V119 · V118 + ONE-FRAME MEMORY SPACING · MINIMUM TWO REAL SAMPLES</header><article><h1>{title}</h1>{body}</article><footer>TRAIN audit:10videos /8,424frames · Native tracking:3OOFprefixes /974frames · no0016/0020tuning · no retraining<span>{i} / 2</span></footer></section>'
newcases=[[r['scene'].replace('-FRCNN',''),r['frame'],r['old_ID'],f"{r['original']['count']} → {r['spacing1']['count']}",'/'.join(str(x) for x in r['spacing1']['GT_owners'])] for r in a['newly_ready_positive_cases']]
C=[]
C.append(page(1,'One-frame spacing enables all 35 positive memory queries.', '''<p><b>Only spacing changes:</b> V118's max(1,round(0.1×fps)) →1frame. Source WRITE overlap≤1.00, target READ≤1.00, <b>minimum2stored samples</b>, bank8, confidence/size, quality/diversity rules, V95biases and model weights stay fixed. Real FPS is retained for age metadata; samples come from two actual frames.</p><div class="flow"><div>Frame359 / source179<br><small>Store sample1<br>GT139</small></div><b>→</b><div>Frame360 / source179<br><small>Now gap1 ≥ required1<br>Store sample2 / GT139</small></div><b>→</b><div>Query frame387<br><small>Two samples available<br>Memory reader enabled</small></div></div>'''+table(['Full TRAIN newly ready case','Query frame','Source ID','Stored samples','Verified slot GT owners'],newcases)+table(['Full TRAIN candidate category','V118 ready','V119 ready','Newly ready'],[['Verified-positive /35',cov['old_ready_verified_positive'],cov['new_ready_verified_positive'],cov['newly_ready_verified_positive']],['Known-negative /330',cov['old_ready_known_negative'],cov['new_ready_known_negative'],cov['newly_ready_known_negative']],['Unknown /1,368',cov['old_ready_unknown'],cov['new_ready_unknown'],cov['newly_ready_unknown']]])+'''<div class="call mm">အရင် memory တစ်ခုသာ ရှိခဲ့တဲ့ positive cases4ခုလုံးမှာ လူတူကြောင်း GTနဲ့အတည်ပြုထားတဲ့ samplesနှစ်ခု ရလာပါတယ်။ ဒါက <b>memory သုံးနိုင်မှု</b> တိုးလာတာပါ။ ID ပြန်ချိတ်မှန်တဲ့ recovery4ခု အသစ်ရပြီလို့ မဆိုလိုပါ။</div><p class="small">The35cases are preselected verified-positive candidates within635natural TRAIN queries, not all GT people or all occlusion episodes. Counts are shared across seeds, not pooled105cases. Minimum2samples remains unchanged; observations may look very similar and are not independent views. The scene13/f387example is availability-only outside the974native metric frames. Real25fps ages remain1.12s /1.08s for frames359/360at query387.</p>'''))
rows=[]
for i,s in enumerate(p['seeds']):
 for lab,name in [('V95',f'V95_s{s}'),('V118: original spacing',f'control_s{s}'),('V119: spacing1frame',f'spacing1_s{s}')]:
  r=ix[name];rows.append([i+1,lab,r['FN'],r['IDSW'],f'{float(r["IDF1"]):.5f}',f'{float(r["HOTA"]):.5f}'])
assert not dec['enabled'] and a['all9prediction_files_identical_toV118']
C.append(page(2,'More usable memory still produces the same tracking outputs.',table(['Seed','Frozen model / spacing','FN ↓','IDSW ↓','IDF1 ↑','HOTA ↑'],rows)+'''<div class="call"><b>Retain V95: IDSW does not decrease; seed1IDF1 remains below V95.</b><div class="mm">V119နဲ့ V118ရဲ့ prediction files9ခုလုံး အတိအကျတူပါတယ်။ Memoryသုံးနိုင်မှု တိုးသော်လည်း ဒီ974framesမှာ tracking performanceမတိုးပါ။</div></div>'''+table(['What actually changed','What did not improve'],[['Native-prefix memory inputs','43/91queries change; ready-pair total167→174; positive readiness7/8→8/8'],['Newly ready native positive','MOT17-11/f105/new21→source18(GT13): V95already makes this correct re-link in all3seeds'],['Full TRAIN write events',f"{a['full_train_write_events']['original']:,} → {a['full_train_write_events']['spacing1']:,}; events include replacements, not independent people or final slots"],['Correctness controls','Original-spacing adapter matches all8,424frames;635query inputs exact;21archived arrays +9zero-strength arrays exact']])+'''<p class="small">Native metrics: MOT17-04 f1–367,05 f1–292,11 f1–315; whole-sequence/combined identity evaluation, not chunk averages. FP770,Frag123,TP14,197stay unchanged. Primaryseed3keeps6/6verified-correct V95action keys but IDSW34→34 fails the predeclared strict-gain requirement. All3seeds/every scene also require FN≤V95,IDSW≤V95,IDF1≥V95.</p><p class="small">Repeated training development, not independent/nestedvalidation; no external or protected inference/tuning. The frozen reader was trained with the original writer distribution. No additional training/sweep followed these results. Technical note: the original evaluator completed native metrics, then used a wrong V117archive path for V118controls. Only the reference lookup was corrected;28control metric rows and30independent IDTPchecks pass. Predictions/metrics/settings were unchanged; original script and failed log are retained.</p>'''))
css='''@page{size:A4 landscape;margin:0}*{box-sizing:border-box}body{margin:0;color:#183244;font:16px "Apple SD Gothic Neo",Arial,sans-serif}section{width:297mm;height:210mm;padding:28px 46px;position:relative;page-break-after:always;background:#fafcfd}section:last-child{page-break-after:auto}header{font-size:12px;letter-spacing:1px;color:#238b82}h1{font-size:25px;margin:12px 0 15px}p{line-height:1.48;margin:11px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:15px;line-height:1.65}table{width:100%;border-collapse:collapse;font-size:14px;margin:11px 0}th{text-align:left;background:#214b65;color:white;padding:7px 8px}td{padding:6px 8px;border-bottom:1px solid #dbe5ea}tr:nth-child(even){background:#edf3f5}.call{padding:12px 17px;background:#f5eee0;border-left:5px solid #b17b45;line-height:1.5;margin:12px 0}.small{font-size:12px;color:#486575}footer{position:absolute;bottom:24px;left:46px;right:46px;border-top:1px solid #d6e1e7;padding-top:9px;font-size:11px;color:#57707e}footer span{float:right}.flow{display:flex;align-items:center;justify-content:space-between;margin:14px 0}.flow div{background:#e1f1ed;border:1px solid #aed4ce;border-radius:8px;padding:12px;text-align:center;font-weight:bold;min-width:260px}.flow small{font-size:13px;font-weight:normal}.flow b{font-size:24px}section:nth-child(2) table{font-size:13px}section:nth-child(2) td{padding:5px 8px}section:nth-child(2) .call{font-size:14px;padding:10px 15px}section:nth-child(2) .mm{font-size:14px}'''
f=D/'V119_One_Frame_Memory_Spacing.html';f.write_text('<!doctype html><meta charset="utf-8"><title>V119 One Frame Memory Spacing</title><style>'+css+'</style>'+''.join(C));print(f)
md='''# V119: V118 with one-frame memory spacing, minimum two real samples

**Decision: retain V95.** Availability improves, but V119produces the same tracking outputs/accepted decisions as V118in all3seeds on the original974TRAINOOFframes. No retraining or follow-up configuration sweep.

## Intervention

Only memory write spacing changes from max(1,round(0.1×fps)) to1frame. V118source-write overlap1.00,target-read overlap1.00,minimum2source samples,bank8,score≥0.60,minside16,quality=score×(1−overlap),diversitycos0.95,model weights,strength1 and V95biases remain fixed. Real FPS remains unchanged in age metadata; no fake-FPS shortcut. The reader's ≥2sample check is pinned unchanged.

Bank119inherits original quality/storage state. Its step is a literal copy of Bank114step with only the spacing expression replaced. Default-spacing Bank119is shadow-verified against original Bank114for all8,424TRAINframes (writes/stats/flags) and all635query inputs (memory/meta/mask/current). Duplicate same-frame observations are not stored as two samples. Two consecutive observations can still be highly similar; they are not two independent views.

## Memory availability:10TRAINvideos /8,424frames /635naturalqueries

| Candidate category | V118ready | V119ready | Newly ready |
|---|---:|---:|---:|
'''
for kind,label in [('verified_positive','Verified-positive /35'),('known_negative','Known-negative /330'),('unknown','Unknown /1,368')]:md+=f"|{label}|{cov['old_ready_'+kind]}|{cov['new_ready_'+kind]}|{cov['newly_ready_'+kind]}|\n"
md+='''
All four newly ready positives have two stored descriptors with verified same-person slot owners. Unknown remains unknown, not negative. Positive35is a fixed candidate-conditioned subset, not all GTpeople or all occlusions; it is common across seeds, not105independent cases. Extra memory access for negative/unknown candidates is not new detector FP.

- MOT17-11/f105 source18:1→2samples, bothGT13.
- MOT17-13/f387 source179:1→2samples, bothGT139.
- MOT17-13/f500 source262:1→2samples, bothGT21.
- DanceTrack0006/f773 source37:1→2samples, bothGT3.

Source179writes f359and360now both succeed. Atf387the reader has two actual past samples; its real25fps age values are1.12s/1.08s. V118rejects f360because it requires a2frame interval. This scene13case is a causal availability audit outside the974native tracking prefixes; no scene13tracking recovery claim follows.

## Native combined metrics:3TRAINOOFprefixes /974frames

| Seed | Model | FN | IDSW | IDF1 | HOTA |
|---|---|---:|---:|---:|---:|
'''
for i,s in enumerate(p['seeds']):
 for lab,name in [('V95',f'V95_s{s}'),('V118',f'control_s{s}'),('V119spacing1',f'spacing1_s{s}')]:
  r=ix[name];md+=f"|{i+1}|{lab}|{r['FN']}|{r['IDSW']}|{float(r['IDF1']):.5f}|{float(r['HOTA']):.5f}|\n"
md+=f'''
Native-prefix positive readiness7/8→8/8. Memory payload changes in43/91queries, ready-pair total167→174. FullTRAINwrite events {a['full_train_write_events']['original']:,}→{a['full_train_write_events']['spacing1']:,}; write events include replacements, not unique people/observations or final bank slots. All9prediction files and all accepted action sets are identical to V118.

The sole newly ready positive in the native subset, MOT17-11/f105/new21→source18(GT13), is already correctly re-linked by V95in all3seeds. New availability therefore provides no new successful recovery there. The other3new positives are only measured for availability, not included in native performance testing. Availability100%of these35candidates is not100%tracking recall.

FN7,822,IDSW34,FP770,Frag123,TP14,197are unchanged in all main arms. Compared with V95, V119IDF1deltas are −0.02163 /+0.04867 /0points, already present with V118. No additional gain is attributable to one-frame spacing. Native sequence/combined identity evaluation is used; no frame-chunk IDF1/HOTA averaging.

## Frozen decision rule

All3seeds/every scene+combined:FN≤same-seedV95,IDSW≤V95,IDF1≥V95. Primaryseed3must strictly reduce combinedIDSW and preserve actual verified-correctV95action keys. Primarykeeps6/6keys but IDSW34→34; seed1IDF1drops. Criteria fail; retain V95. No other threshold,minimumsample,quality,bias,strength or epoch changes were attempted after metrics.

## Verification and technical correction

- Original-spacing Bank119shadow matches original bank across8,424frames and635query inputs.
- 21archived control arrays +9zero-strength teacher arrays exact.
- 28archived native metric rows exact;30independentIDTPchecks.
- All model weights/buffers, output geometry, realFPS metadata, V82states and original eligibility unchanged during tracking.
- Predictions locked before nativeGTmetrics. Runtime bank/reader decisions do not use GT.

Original frozen evaluate119.py computed and exported all native metrics, then failed its archive lookup: renamed V118relaxed controls were accidentally looked up in V117CSV. The original script/log remain unchanged. finish_evaluation119.py verifies the completed results against the correct V118CSV, as the preregistered policy intended. Metrics/predictions are not recomputed or modified; only the verification reference is corrected. See results/evaluation_correction.json for hashes and scope. Experiment settings, selection criteria and model weights were not changed.

## Scope and limits

Repeated training development, not independent or nested validation. Native performance only MOT17-04 f1–367,05 f1–292,11 f1–315. Other TRAINframes are availability audits only. The frozen reader was trained under the older writer distribution; no training for the denser bank was performed. No DanceTrack0016/0020,0023/0024/0027 or V67protected inference/evaluation/tuning.

## Files

- [Illustrated report](../../pdf/V119_One_Frame_Memory_Spacing.pdf)
- [Full native metrics](results/tracking/train/metrics.csv), [combined metrics](results/tracking/train/combined_metrics.csv)
- [All positive cases](results/positive_cases.json), [source179writes](results/source179_write_decisions.json)
- [New native-positive action check](results/new_native_positive_action_check.json)
- [Action differences](results/action_changes.json), [decision](results/decision.json), [evaluation correction](results/evaluation_correction.json)
- Plan/code/model hashes: results/plan.json,plan_lock.json; final manifest: results/completion.json.
'''
(c.H/'README.md').write_text(md)
