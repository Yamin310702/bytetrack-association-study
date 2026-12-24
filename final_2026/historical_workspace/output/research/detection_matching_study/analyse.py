"""Verify aggregate metrics; report paired mechanism deltas without cherry-picking."""
import csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=read(OUT/'metrics.csv');lookup={(r['sequence'],r['variant']):r for r in rows}
combined=read(OUT/'combined_metrics.csv');names=[r['variant'] for r in combined if r['variant']!='official_reference']
scenes=sorted({r['sequence'] for r in rows}-{'COMBINED_SEQ'})
assert len(rows)==64 and len(scenes)==7 and len(names)==8
counts=['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN','low_visibility_gt','low_visibility_matched']
keys=['FP','FN','IDSW','Frag','IDF1','HOTA']
checks=json.loads((OUT/'checks.json').read_text());assert all(checks['all_14_plain_exports_exact'].values())
for name in names:
    for key in counts:assert int(lookup['COMBINED_SEQ',name][key])==sum(int(lookup[s,name][key]) for s in scenes),(name,key)
for r in rows:
    assert abs(float(r['IDF1'])-200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFP'])+int(r['IDFN'])))<1e-9
pairs=[('plain','fused_reward','score_reward_only'),('fused_reward','fused_gate','gate_only'),('fused_gate','fused_lap','assignment_objective_only'),('plain','fused_lap','all_three')]
deltas=[];summaries=[]
for pool in ['joint','priority']:
    for a,b,label in pairs:
        for scene in scenes+['COMBINED_SEQ']:
            r=lookup[scene,pool+'_'+a];z=lookup[scene,pool+'_'+b]
            deltas.append(dict(sequence=scene,pool=pool,comparison=label,reference=a,variant=b,**{'delta_'+k:float(z[k])-float(r[k]) for k in keys}))
        d=deltas[-1];wins={k:sum(float(lookup[s,pool+'_'+b][k])>float(lookup[s,pool+'_'+a][k])+1e-9 for s in scenes) for k in ['IDF1','HOTA']}
        summaries.append(dict(d,**{k+'_scenes_improved':v for k,v in wins.items()}))
write(OUT/'mechanism_deltas.csv',deltas);write(OUT/'combined_mechanism_deltas.csv',summaries)
best_i=max((r for r in combined if r['variant']!='official_reference'),key=lambda r:float(r['IDF1']))
best_h=max((r for r in combined if r['variant']!='official_reference'),key=lambda r:float(r['HOTA']))
report=['DETECTION CONFIDENCE / MATCHING STUDY','',
 'Scope: 7 previously inspected MOT17 half-validation windows / 2652 frames. Exploratory development data; no held-out claim.',
 'Initialization fixed: birth >=.70, immediate first-frame activation. Same frozen detector inputs and original Kalman/lifecycle/output geometry.',
 'Two pools: joint; confirmed-high then confirmed-low then tentative-high (priority).',
 '', 'Model equations:',
 'plain: quality=IoU; eligible IoU>=.30 and score>=.60; cardinality-first then summed quality.',
 'fused_reward: quality=IoU*score; SAME IoU>=.30 eligibility and cardinality-first objective.',
 'fused_gate: quality=IoU*score; eligible 1-quality<=.80 and score>=.60; cardinality-first objective.',
 'fused_lap: SAME fused gate/cost; LAPJV extend_cost=True, cost_limit=.80; unmatched choices permitted.',
 'The gate change can admit IoU below .30 for high confidence, and reject some just-above-.30 boxes at low high-band confidence. It is not simply a uniformly tighter gate.',
 'Example: IoU=.80/score=.61 => quality=.488; IoU=.70/score=.99 => quality=.693. Fused ranking prefers the second.',
 'Low-score matching is unchanged. All high pools use cost limit .80; official tentative limit .70 is deliberately not introduced.',
 '', 'variant | FP | FN | IDSW | Frag | IDF1 | HOTA']
for r in combined:report.append(r['variant']+' | '+' | '.join(f'{float(r[k]):.4f}' if k in ['IDF1','HOTA'] else r[k] for k in keys))
report+=['','PAIRED EFFECTS (new minus reference; score values in percentage points)']
for d in summaries:
    report.append(d['pool']+' / '+d['comparison']+': '+', '.join(k+' '+f'{d["delta_"+k]:+.4f}' for k in keys)+f'; IDF1 improved {d["IDF1_scenes_improved"]}/7 scenes, HOTA improved {d["HOTA_scenes_improved"]}/7 scenes.')
report+=['',f'Highest aggregate custom IDF1 in this study: {best_i["variant"]} ({float(best_i["IDF1"]):.4f}).',f'Highest aggregate custom HOTA in this study: {best_h["variant"]} ({float(best_h["HOTA"]):.4f}).',
 '', 'မြန်မာလို ရှင်းလင်းချက်',
 'ဒီစမ်းသပ်မှုက YOLO ကို ပြန် train လုပ်ခြင်းမဟုတ်ပါ။ Detector ထုတ်ပြီးသား box တူတူကို ဘယ် track နဲ့ချိတ်မလဲ ဆိုတာကိုသာ ပြောင်းစမ်းထားပါတယ်။',
 '၁။ plain — box ထပ်နေမှု IoU ကိုသာ အသုံးပြုပါတယ်။',
 '၂။ fused_reward — IoU × detection confidence နဲ့ ဦးစားပေးရွေးပါတယ်။ လက်ခံခွင့်ရှိတဲ့ pair စည်းမျဉ်းကို မပြောင်းပါ။',
 '၃။ fused_gate — ဦးစားပေးစည်းမျဉ်းတူပေမယ့် လက်ခံနိုင်သော pair ကို IoU × confidence ≥ 0.20 အဖြစ် ပြောင်းပါတယ်။',
 '၄။ fused_lap — လက်ခံခွင့်တူပေမယ့် အရေအတွက်များများချိတ်ရန် ဦးစားပေးခြင်းအစား cost နဲ့ unmatched ရွေးချယ်မှုကို ချိန်ဆပါတယ်။',
 'ပြောင်းလဲချက်တစ်ခုချင်းရဲ့ အကျိုးကို အထက်ပါ paired effects မှာ ကြည့်ရပါမယ်။ FP/FN/IDSW/Frag နဲ့ IDF1/HOTA အားလုံးကို အတူကြည့်ပြီး ဆုံးဖြတ်ရပါမယ်။',
 'IDSW တစ်ခုတည်းလျော့ခြင်းက နည်းလမ်းတစ်ခုလုံး ပိုကောင်းကြောင်း သက်သေမဟုတ်ပါ။ ရလဒ်ကောင်းတစ်ခုရခြင်းကလည်း official ByteTrack နှင့် အပြည့်အဝတူကြောင်း မဆိုလိုပါ။',
 '', 'Verification: 14 unchanged plain scene controls byte-exact; unique output IDs/detections; synthetic ranking, gate and objective controls; 64 audited metric rows; aggregate counts and IDF1 formula verified. Original source unchanged.',
 'Remaining official differences include tentative-stage limit, strict confidence boundaries, xyah state/noise, lost-track handling and smoothed output boxes. No claims of statistical significance or external generalization.',
 '', 'Reproduce:', '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/detection_matching_study/run.py', '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/detection_matching_study/analyse.py']
report += ['', 'RESEARCH INTERPRETATION',
 'Score fusion and cost-limited LAP assignment are existing ByteTrack mechanisms, not a new proposed method. This verifies custom implementation differences. Paired effects are conditional sequential ablations, not an exhaustive factorial design.',
 'Matching changes improve identity metrics on identical detector inputs, so detector recall alone does not explain the remaining gap in this setup. This does not identify the cause of every individual identity error.',
 'Compared with the previous best joint_plain custom setting, priority_fused_lap gives FP -64, FN -1, IDSW -30, Frag -12, IDF1 +0.9897 points, HOTA +0.6947 points. IDF1 improves in 7/7 scenes; HOTA improves in 6/7, decreasing in MOT17-11.',
 'ဒီနည်းတွေက မူလ ByteTrack မှာရှိပြီးသား mechanism များပါ။ ကိုယ်ပိုင် code ကို စစ်ဆေးပြီး ဘယ်ကွာခြားချက်က သက်ရောက်လဲ ခွဲစမ်းထားခြင်းဖြစ်ပါတယ်။ Research method အသစ် ရပြီလို့ မဆိုလိုသေးပါ။ Detector တူတူနဲ့ matching ပြောင်းလို့ ရလဒ်ကောင်းလာတာကြောင့် ကျန်ပြဿနာအားလုံးကို detection တစ်ခုတည်းကြောင့်လို့ မယူဆရပါ။']
(OUT/'report.txt').write_text('\n'.join(report)+'\n')
checks.update(all_combined_counts_verified=True,IDF1_formula_verified=True,paired_delta_rows=len(deltas))
(OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2))
print('\n'.join(report))
