"""Scene deltas, factorial interaction and exported-detection changes."""
from collections import Counter
import csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=read(OUT/'metrics.csv');lookup={(r['sequence'],r['variant']):r for r in rows}
keys=['FP','FN','IDSW','Frag','IDF1','HOTA'];scenes=sorted({r['sequence'] for r in rows}-{'COMBINED_SEQ'})
scene_deltas=[]
for scene in scenes:
 a=lookup[scene,'baseline060']
 for variant in ['birth070','firstframe060','birth070_firstframe']:
  z=lookup[scene,variant]
  scene_deltas.append(dict(sequence=scene,variant=variant,**{'delta_'+k:float(z[k])-float(a[k]) for k in keys}))
write(OUT/'scene_deltas.csv',scene_deltas)
interaction=[]
for key in keys:
 values={v:float(lookup['COMBINED_SEQ',v][key]) for v in ['baseline060','birth070','firstframe060','birth070_firstframe']}
 interaction.append(dict(metric=key,interaction_both_minus_birth_minus_first_plus_baseline=values['birth070_firstframe']-values['birth070']-values['firstframe060']+values['baseline060']))
write(OUT/'factorial_interaction.csv',interaction)
changes=[]
for scene in scenes:
 def outputs(v,first):
  # Ignore arbitrary tracker IDs. Compare actual exported cached detections.
  result=Counter()
  for row in csv.reader((OUT/'MOT17/trackers'/v/'data'/(scene+'.txt')).open()):
   frame=int(row[0])
   if (frame==1)==first:result[(frame,*row[2:7])]+=1
  return result
 for first in [True,False]:
  a=outputs('baseline060',first);b=outputs('firstframe060',first)
  changes.append(dict(sequence=scene,portion='frame1' if first else 'later_frames',gained_exported_detections=sum((b-a).values()),lost_exported_detections=sum((a-b).values())))
write(OUT/'firstframe_output_changes.csv',changes)
for variant in ['baseline060','birth070','firstframe060','birth070_firstframe']:
 total=lookup['COMBINED_SEQ',variant]
 for k in ['FP','FN','IDSW','Frag','IDTP','IDFN','IDFP','low_visibility_gt','low_visibility_matched']:
  assert int(total[k])==sum(int(lookup[s,variant][k]) for s in scenes)
for r in rows:assert abs(float(r['IDF1'])-200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFP'])+int(r['IDFN'])))<1e-9
selected=[r for r in scene_deltas if r['variant']=='birth070_firstframe']
gain=sum(r['delta_HOTA']>0 for r in selected);loss=sum(r['delta_HOTA']<0 for r in selected)
later={k:sum(r[k] for r in changes if r['portion']=='later_frames') for k in ['gained_exported_detections','lost_exported_detections']}
lines=['\nCONTROLLED FINDINGS',
 '1. Birth .70 alone: FP -400, IDSW -29, Frag -40, but FN +404 versus baseline. IDF1 +0.6714 points, HOTA +0.2193 points.',
 '2. Initial-frame activation alone: FN -141, FP unchanged, IDSW +1 and Frag +1. IDF1 +0.0941 points, HOTA +0.1694 points.',
 '3. Both changes: FP -394, FN +275, IDSW -30, Frag -40. IDF1 +0.7778 points, HOTA +0.3907 points.',
 f'4. Both changes raise scene HOTA in {gain}/7 scenes and lower it in {loss}/7 (MOT17-05). No statistical significance claim.',
 '5. Both remain behind official reference: IDSW 230 versus 173; IDF1 78.7617 versus 79.9700; HOTA 67.4047 versus 67.9448.',
 f'6. First-frame activation is not only an extra initial output. After frame 1, exported detections gained={later["gained_exported_detections"]}, lost={later["lost_exported_detections"]}. These are output-set changes, not GT-correct detections or unique people.',
 '\nမြန်မာလို ရှင်းလင်းချက်',
 'Birth threshold ကို 0.70 မြှင့်လျှင် track အသစ် အလွယ်မစတော့လို့ FP နှင့် IDSW လျော့ပါတယ်။ ဒါပေမယ့် လူတချို့ကို စတင်ခြေရာမခံနိုင်တော့လို့ FN တိုးပါတယ်။',
 'ပထမ frame ကို ချက်ချင်း activate လုပ်ခြင်းက စစချင်း လွတ်သွားမှုကို လျှော့ပေးပြီး နောက် frame များ၏ track state ကိုပါ ပြောင်းနိုင်ပါတယ်။',
 'နှစ်ခုပေါင်းသုံးရာ combined IDF1/HOTA တိုးသော်လည်း FN ပိုများပြီး scene တိုင်း မကောင်းပါ။ ဒီ setting ကို အကောင်းဆုံး solution အဖြစ် မသတ်မှတ်သေးပါ။',
 'လက်ရှိသက်သေက initialization differences များသည် baseline gap အချို့ကို ဖြစ်စေကြောင်းဖြစ်ပါတယ်။ Official algorithm နှင့် တူပြီဟု မဆိုနိုင်ပါ။ Kalman state၊ score fusion၊ matching pool/order နှင့် output geometry ကွာခြားမှုများ ကျန်ရှိပါတယ်။',
 '\nSuggested professor explanation:',
 'I isolated two initialization differences while fixing detections and matching. Together they improved IDF1 and reduced ID switches, but increased misses. They explain part of the baseline gap, rather than establishing full ByteTrack equivalence.',
 '\nReproduce:',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/birth_activation_study/run.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/birth_activation_study/analyse.py']
p=OUT/'report.txt';text=p.read_text();marker='\nCONTROLLED FINDINGS'
if marker in text:text=text.split(marker)[0]
p.write_text(text+'\n'+'\n'.join(lines)+'\n')
checks=json.loads((OUT/'checks.json').read_text());checks.update(combined_counts_verified=True,IDF1_formula_verified=True,both_HOTA_scene_gains=gain,both_HOTA_scene_losses=loss,firstframe_later_export_changes=later)
(OUT/'analysis_checks.json').write_text(json.dumps(checks,indent=2))
print('PASS: scene deltas, interactions, counts and audited IDF1 verified.')
print(later)
