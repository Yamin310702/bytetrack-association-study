import common118 as c
import json,csv
p=c.verify();O=c.OUT;D=c.H.parents[1]/'pdf';D.mkdir(exist_ok=True);a=json.loads((O/'analysis.json').read_text());cov=json.loads((O/'coverage_counts.json').read_text());dec=json.loads((O/'decision.json').read_text());rr=list(csv.DictReader((O/'tracking/train/combined_metrics.csv').open()));ix={r['variant']:r for r in rr};special=json.loads((O/'source179_write_decisions.json').read_text());cases=json.loads((O/'positive_cases.json').read_text());case=next(r for r in cases if r['scene']=='MOT17-13-FRCNN' and r['frame']==387)
def table(h,rows):return '<table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
def page(i,title,body):return f'<section><header>V118 · SINGLE SOURCE-WRITE OVERLAP ABLATION · NO RETRAINING</header><article><h1>{title}</h1>{body}</article><footer>TRAIN memory audit:10videos /8,424frames · Native tracking:3OOFprefixes /974frames · no0016/0020tuning<span>{i} / 2</span></footer></section>'
C=[]
case_rows=[[r['frame'],'Original ≤0.30' if r['arm']=='original' else 'Relaxed ≤1.00',f'{r["overlap"]:.3f}',r['expected_decision'],f'{r["source_count_before"]} → {r["source_count_after"]}'] for r in special]
C.append(page(1,'Removing the write gate exposes the spacing constraint.', '''<p><b>One parameter:</b> source WRITE overlap maximum0.30→1.00. Frozen V117models, target READ1.00, source spacing, minimum2samples, bank8, confidence/size, diversity, V95bias and residual strength all stay unchanged. Quality ranking remains <b>score ×(1−overlap)</b>: this removes a hard exclusion, not every use of overlap.</p><h2>MOT17-13: source179 before the positive query at frame387</h2>'''+table(['Frame','Source write rule','Overlap fraction','Actual write decision','Stored samples'],case_rows)+'''<div class="flow"><div>Frame359<br><small>Overlap allowed<br>Store first sample</small></div><b>→</b><div>Frame360<br><small>Gap1 &lt; required2frames<br>Spacing rejection</small></div><b>→</b><div>Query frame387<br><small>Only1sample &lt; required2<br>Memory reader still unavailable</small></div></div><div class="call mm">Overlap ပိတ်ဆို့မှုကို ဖယ်လိုက်တဲ့အခါ memory 0ခုကနေ 1ခု ဖြစ်လာပါတယ်။ ဒါပေမယ့် နောက် frame က spacing rule မှာ ပယ်ခံရလို့ memory နှစ်ခု မပြည့်ပါ။ ဒီ case မှာ overlap rule တစ်ခုတည်းကို ဖယ်ရုံနဲ့ မလုံလောက်ပါ။</div>'''+table(['Full TRAIN candidate category','Original ready','Relaxed ready','Newly ready'],[['Verified-positive /35',31,31,0],['Known-negative /330',292,319,27],['Unknown /1,368',1080,1181,101]])+'''<p class="small">At25fps, existing spacing=max(1,round(0.1×25))=2frames. The newly stored f359descriptor has verified GT139, matching the target person, but cannot satisfy the two-sample rule alone. Overlap fraction is intersection/own-box area, not IoU. Negative/unknown counts are existing candidate memory access, not new detector FP boxes. This scene13case is a causal availability audit outside the974native tracking frames.</p>'''))
rows=[]
for i,s in enumerate(p['seeds']):
 for lab,name in [('V95',f'V95_s{s}'),('V117: source≤0.30',f'control_s{s}'),('V118: source≤1.00',f'relaxed_s{s}')]:
  r=ix[name];rows.append([i+1,lab,r['FN'],r['IDSW'],f'{float(r["IDF1"]):.5f}',f'{float(r["HOTA"]):.5f}'])
verdict='Predeclared training criteria pass; independent frozen validation is still needed.' if dec['enabled'] else 'Retain V95: no strict IDSW improvement, and seed1IDF1 remains below V95.'
C.append(page(2,'More stored memory did not change the tracking result.',table(['Seed','Model / source-write rule','FN ↓','IDSW ↓','IDF1 ↑','HOTA ↑'],rows)+f'''<div class="call"><b>{verdict}</b><div class="mm">Source-write overlap rule ကို ဖယ်ပြီးလည်း IDSW မလျော့ပါ။ V118နဲ့ V117ရဲ့ prediction files 9ခုလုံး အတိအကျတူပါတယ်။ V95ကို ဆက်ထားပါမယ်။</div></div>'''+table(['Observed intervention effect','Verified result'],[['Source write events / all8,424TRAINframes',f"{a['full_train_write_events']['original']:,} → {a['full_train_write_events']['relaxed']:,}; write events include replacements, not unique people or final memory slots"],['974-frame contexts','Memory payload changes in37/91queries; ready-pair total137→167; positive readiness7/8→7/8'],['Final decisions','No accepted-action changes versus V117;9/9prediction files exactly identical'],['Checks','21archived controls +9zero-strength arrays exact;28archived metric rows exact;30independent IDTP checks']])+'''<p class="small">Native tracking only: MOT17-04 f1–367,05 f1–292,11 f1–315. All arms retain FP770, Frag123 and TP14,197. Native sequence/combined metrics are used, not averaged frame-chunk IDF1/HOTA. Primary seed3preserves6/6verified-correct V95actions; its IDSW34→34 fails the strict-improvement condition.</p><p class="small">This demonstrates that the tested hard write exclusion alone is insufficient under the remaining frozen rules. It does not prove that spacing should be removed, that storing mixed crops is safe, or that all overlap-related quality rules are irrelevant. The reader was trained with strict source writes; no retraining for the broader bank distribution was attempted. Reused training development, not independent validation; no external or protected-scene tuning.</p>'''))
css='''@page{size:A4 landscape;margin:0}*{box-sizing:border-box}body{margin:0;color:#183244;font:16px "Apple SD Gothic Neo",Arial,sans-serif}section{width:297mm;height:210mm;padding:28px 46px;position:relative;page-break-after:always;background:#fafcfd}section:last-child{page-break-after:auto}header{font-size:12px;letter-spacing:1px;color:#238b82}h1{font-size:25px;margin:12px 0 15px}h2{font-size:19px;margin:14px 0 8px}p{line-height:1.48;margin:11px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:15px;line-height:1.65}table{width:100%;border-collapse:collapse;font-size:14px;margin:11px 0}th{text-align:left;background:#214b65;color:white;padding:8px}td{padding:7px 8px;border-bottom:1px solid #dbe5ea}tr:nth-child(even){background:#edf3f5}.call{padding:12px 17px;background:#f5eee0;border-left:5px solid #b17b45;line-height:1.5;margin:12px 0}.small{font-size:12px;color:#486575}footer{position:absolute;bottom:24px;left:46px;right:46px;border-top:1px solid #d6e1e7;padding-top:9px;font-size:11px;color:#57707e}footer span{float:right}.flow{display:flex;align-items:center;justify-content:space-between;margin:14px 0}.flow div{background:#e1f1ed;border:1px solid #aed4ce;border-radius:8px;padding:12px;text-align:center;font-weight:bold;min-width:260px}.flow small{font-size:13px;font-weight:normal}.flow b{font-size:24px}section:nth-child(1) td{padding:5px 8px}section:nth-child(1) th{padding:6px 8px}section:nth-child(2) table{font-size:13px}section:nth-child(2) td{padding:5px 8px}section:nth-child(2) .call{font-size:14px;padding:10px 15px}section:nth-child(2) .mm{font-size:14px}'''
f=D/'V118_Source_Write_Overlap_Test.html';f.write_text('<!doctype html><meta charset="utf-8"><title>V118 Source Write Overlap Test</title><style>'+css+'</style>'+''.join(C));print(f)
md='''# V118: source-write overlap hard gate test

**Decision: retain V95.** Removing the source-write hard exclusion does not improve native tracking on the original974OOF training frames. V118 and V117 prediction files and accepted actions are identical in all3seeds.

Only source WRITE overlap max changes0.30→1.00. Target READ1.00, V117checkpoints, V95teachers/biases, strength1, bank8, minimum2source samples, confidence≥0.60, minimumside16, temporal spacing and diversity remain fixed. No retraining or additional settings were tried. The unchanged quality rank is score×(1−overlap); this test does not remove every influence of overlap.

## Causal case: MOT17-13/frame387, source179, targetGT139

- Original: source observations f359(overlap0.364) and f360(0.370) both fail write quality;0stored samples.
- Relaxed: f359is stored (verified GT139). f360passes the relaxed overlap gate but is rejected because the gap is1frame and the fixed25fps spacing requires2frames.
- At queryf387only1source sample exists; the fixed2sample requirement still disables memory reading. The source-overlap gate and spacing interact; removing one does not necessarily enable the reader.
- This case is outside the974native tracking prefixes. It is verified by the fullTRAIN availability audit, not by an additional scene13tracking accuracy claim.

## Availability:10TRAINvideos /8,424frames /635naturalqueries

| Candidate category | Original ready | Relaxed ready | Newly ready |
|---|---:|---:|---:|
| Verified-positive /35 |31|31|0|
| Known-negative /330 |292|319|27|
| Unknown /1,368 |1080|1181|101|

Known-negative means unsafe under existing safe-prior labels; it is not necessarily proof every descriptor is another person. Unknown stays unknown. These counts concern existing memory-enabled candidate pairs, not newly detected boxes or detection FP.

Source write events increase10,709→11,990 across allTRAINframes. Events include replacements; these are not unique observations, final memory slots or independent people. Native-prefix memory changes in37/91queries and ready-pair total137→167; positive readiness remains7/8→7/8. Readiness denominators35(fullTRAIN) and8(nativeprefixes) must stay separate.

## Native combined metrics:3TRAINOOFprefixes /974frames

| Seed | Model | FN | IDSW | IDF1 | HOTA |
|---|---|---:|---:|---:|---:|
'''
for i,s in enumerate(p['seeds']):
 for lab,name in [('V95',f'V95_s{s}'),('V117originalsourcewrite',f'control_s{s}'),('V118relaxedsourcewrite',f'relaxed_s{s}')]:
  r=ix[name];md+=f"|{i+1}|{lab}|{r['FN']}|{r['IDSW']}|{float(r['IDF1']):.5f}|{float(r['HOTA']):.5f}|\n"
md+='''
All arms have FP770,Frag123,TP14,197. All nine V118prediction files and accepted actions equal V117exactly. V95comparison still has seed1IDF1−0.02163,seed2+0.04867,seed3unchanged; those deltas already existed before this write-gate test. No additional improvement is attributable to V118.

## Acceptance and verification

Before replay, require all3seeds/every scene+combined FN≤V95,IDSW≤V95,IDF1≥V95;primaryseed3strictly fewer combined IDSW and preservation of verified-correct V95actions. Primarykeeps6/6correctkeys but IDSW34→34 and seed1IDF1drop fail the rule. Retain V95; no other rule is changed after results.

- 21archived control arrays and9zero-strength arrays exact.
- 28archived native metric rows exact;30independentIDTPchecks.
- Model weights/buffers, all output boxes, raw V82 states and original eligibility fixed.
- Prediction hashes locked before native GT evaluation; runtime model inputs are GT-free.
- Synthetic preflight verifies that relaxing write overlap permits storage but does not bypass spacing/minimum2.

This is reused training-only development, not independent or nestedvalidation. The reader was trained under strict source writes, so the new bank is a distribution change; no retraining for it was performed. The result does not show that spacing should be removed, all overlap-related rules are irrelevant, or mixed crops are safe. It establishes that this single hard-gate change is insufficient here.

No DanceTrack0016/0020,0023/0024/0027 or V67protected-scene inference/evaluation/tuning. All10TRAINvideos are used for causal memory availability only. Native metrics use original MOT17-04 f1–367,05 f1–292,11 f1–315; native combined identity evaluation, never averaged chunk IDF1/HOTA.

## Files

- [Illustrated report](../../pdf/V118_Source_Write_Overlap_Test.pdf)
- [Full native metrics](results/tracking/train/metrics.csv), [combined metrics](results/tracking/train/combined_metrics.csv)
- [Source179actual write decisions](results/source179_write_decisions.json)
- [All35positive cases and slot owners](results/positive_cases.json)
- [Coverage counts](results/coverage_counts.json), [decision](results/decision.json), [action changes](results/action_changes.json)
- Frozen protocol and hashes: results/plan.json andplan_lock.json; results/train_complete.json, evaluation_complete.json andcompletion.json.
'''
(c.H/'README.md').write_text(md)
