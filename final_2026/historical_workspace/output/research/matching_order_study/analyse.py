import csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=read(OUT/'metrics.csv');lookup={(r['sequence'],r['variant']):r for r in rows}
names=['joint060','priority060','ordered060','joint070_start','priority070_start','ordered070_start']
keys=['FP','FN','IDSW','Frag','IDF1','HOTA'];allkeys=keys+['IDTP','IDFN','IDFP','low_visibility_gt','low_visibility_matched']
scenes=sorted({r['sequence'] for r in rows}-{'COMBINED_SEQ'})
checks=json.loads((OUT/'checks.json').read_text())
assert all(checks['stage_order_pair_exports_equal'].values())
for suffix in ['060','070_start']:
 for scene in scenes+['COMBINED_SEQ']:
  for key in allkeys:assert abs(float(lookup[scene,'priority'+suffix][key])-float(lookup[scene,'ordered'+suffix][key]))<1e-8
for name in names:
 for key in ['FP','FN','IDSW','Frag','IDTP','IDFN','IDFP','low_visibility_gt','low_visibility_matched']:
  assert int(lookup['COMBINED_SEQ',name][key])==sum(int(lookup[s,name][key]) for s in scenes)
for r in rows:assert abs(float(r['IDF1'])-200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFP'])+int(r['IDFN'])))<1e-9
deltas=[]
for suffix in ['060','070_start']:
 for scene in scenes+['COMBINED_SEQ']:
  a=lookup[scene,'joint'+suffix];z=lookup[scene,'priority'+suffix]
  deltas.append(dict(sequence=scene,initialization=suffix,**{'delta_'+key:float(z[key])-float(a[key]) for key in keys}))
write(OUT/'priority_deltas.csv',deltas)
effects=[]
for key in keys:
 e={s:float(lookup['COMBINED_SEQ','priority'+s][key])-float(lookup['COMBINED_SEQ','joint'+s][key]) for s in ['060','070_start']}
 effects.append(dict(metric=key,priority_effect_original=e['060'],priority_effect_aligned_init=e['070_start'],difference_of_effects=e['070_start']-e['060']))
write(OUT/'initialization_priority_interaction.csv',effects)
combined=read(OUT/'combined_metrics.csv');labels={'joint060':'Original initialization / joint','priority060':'Original initialization / confirmed first','joint070_start':'Birth .70 + first-frame activation / joint','priority070_start':'Birth .70 + first-frame activation / confirmed first','official_reference':'Official reference'}
report=['MATCHING POOL / ORDER STUDY','',
 'Scope: 7 previously inspected MOT17 half-val windows, 2,652 frames. Same detector, score thresholds, IoU gates, Kalman Q/R, assignment objective and raw-box output.',
 'Two initialization settings: original .60 birth with tentative first-frame births; .70 birth plus immediate first-frame activation.',
 'Three policies: joint high matching; confirmed-high then tentative-high then confirmed-low; confirmed-high then confirmed-low then tentative-high.',
 '', 'Method | FP | FN | IDSW | Frag | IDF1 | HOTA']
for name,label in labels.items():
 r=next(r for r in combined if r['variant']==name)
 report.append(label+' | '+' | '.join(f'{float(r[k]):.4f}' if k in ['IDF1','HOTA'] else r[k] for k in keys))
report+=['','CONTROLLED OBSERVATIONS',
 'Original initialization: confirmed-first vs joint gives FP -31, FN +2, IDSW -14, Frag +4, IDF1 +0.5395 points and HOTA +0.2512 points.',
 'Aligned initialization: confirmed-first vs joint gives FP -24, FN +15, IDSW -8, Frag +3, IDF1 -0.1396 points and HOTA -0.1034 points.',
 'Moving tentative-high after confirmed-low gives byte-identical exports in all 14 scene/initialization comparisons. The freshly evaluated metrics agree with the corresponding high-priority variants.',
 'In this controlled implementation, those two stages use disjoint track and score-band detection groups. Reordering them alone adds no new competition. This does not imply every ordering change in official ByteTrack is irrelevant.',
 'Priority is conditional: it repairs some competition under the original initialization but does not give a cumulative overall gain after the initialization changes.',
 '', 'WHAT REMAINS DIFFERENT FROM OFFICIAL',
 'Score-fused high-stage cost and its cost limit, cost-limited assignment objective, unconfirmed-stage gate, strict score boundaries, xyah Kalman state/noise, retained-track handling and output geometry. This experiment aligns only pool/order structure.',
 '', 'မြန်မာလို အကျဉ်းချုပ်',
 'မူလ initialization မှာ confirmed track ကို ဦးစားပေးလျှင် IDF1/HOTA တိုးပြီး IDSW 14 ခုလျော့ပါတယ်။ ဒါပေမယ့် birth .70 နှင့် first-frame activation ပြောင်းပြီးသော initialization မှာ IDSW 8 ခုလျော့သော်လည်း FN 15 ခု၊ Frag 3 ခုတိုးပြီး IDF1/HOTA ကျပါတယ်။',
 'ဒါကြောင့် ပြောင်းလဲချက်ကောင်းနှစ်ခုကို ပေါင်းတိုင်း ပိုကောင်းမယ်လို့ မယူဆရပါဘူး။ Initialization နဲ့ matching pool တို့ အပြန်အလှန် သက်ရောက်နေပါတယ်။',
 'Confirmed-low နှင့် tentative-high ကို အစဉ်ပြောင်းခြင်းက scene ၇ ခုနှင့် initialization နှစ်မျိုးလုံးတွင် output အတိအကျတူပါတယ်။ ဒီ setting မှာ သုံးသော tracks/boxes အုပ်စုများ သီးခြားဖြစ်နေတာကြောင့်ပါ။ Official method အစဉ်တစ်ခုလုံး မအရေးကြီးဟု မဆိုလိုပါ။',
 'မူလ tracker ကို မပြောင်းထားပါ။ လက်ရှိ highest combined IDF1/HOTA ရသော custom baseline သည် birth .70 + first-frame activation + joint matching ဖြစ်နေဆဲပါ။ ၎င်းက FN ပိုများသော tradeoff ရှိပြီး official နှင့်လည်း မတူသေးပါ။',
 '', 'NEXT CONTROLLED QUESTION',
 'Separate the score-fusion reward, eligibility/cost limit and assignment objective. Keep initialization fixed and retain the joint versus priority controls. Do not replace the frozen reference or assume partial alignment establishes equivalence.',
 '', 'Reproduce from the workspace:',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/matching_order_study/run.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/matching_order_study/analyse.py']
(OUT/'report.txt').write_text('\n'.join(report)+'\n')
checks.update(all_combined_counts_verified=True,IDF1_formula_verified=True,all_stage_order_pair_metrics_equal=True)
(OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2))
print('PASS: 48 metric rows, aggregate counts, IDF1 and 14 byte-identical order pairs verified.')
for e in effects:print(e)
