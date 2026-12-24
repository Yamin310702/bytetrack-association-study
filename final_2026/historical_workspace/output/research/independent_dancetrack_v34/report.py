from pathlib import Path
import json,csv,hashlib,statistics,html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PREV=HERE.parent/'independent_dancetrack_v32'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def main():
 plan=json.loads((OUT/'holdout_plan.json').read_text());ready=json.loads((OUT/'readiness.json').read_text());checks=json.loads((OUT/'evaluation_checks.json').read_text());assert checks['identity_oracle_all24_cases_pass']
 lock=json.loads((OUT/'execution_source_lock.json').read_text());assert all(sha(p)==h for p,h in lock['source_sha256'].items());assert sha(PREV/'results/metrics.csv')==plan['previous_metrics_sha256']
 rows=read(OUT/'means.csv');combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'];old=read(PREV/'results/means.csv')+read(PREV/'appearance_control/results/means.csv');app=next(r for r in combined if r['group']=='Appearance_only');base=next(r for r in combined if r['group']=='IoU_KF');deltas=[];keys=['IDF1','HOTA','DetA','AssA','FP','FN','IDSW','Frag']
 for ref in [base,app]:
  for r in combined:
   if r['group'] in ['V29_uniform','V31_rollout_data']:deltas.append(dict(reference=ref['group'],group=r['group'],**{k:float(r[k])-float(ref[k]) for k in keys}))
 (OUT/'deltas.json').write_text(json.dumps(deltas,indent=2))
 labels=['Own IoU\n+ KF','Appearance\nonly','Appearance\n+ V29 MLP','Appearance\n+ V31 MLP'];colors=['#8190a6','#dfae62','#3c8ca9','#4c9c86'];fig,axes=plt.subplots(2,3,figsize=(14,8))
 for ax,key in zip(axes.flat,['IDF1','HOTA','IDSW','Frag','FP','FN']):
  vals=[float(r[key]) for r in combined];sd=[float(r[key+'_seed_SD']) for r in combined];ax.bar(range(4),vals,yerr=sd,capsize=3,color=colors,width=.66);ax.set_xticks(range(4),labels,fontsize=9);ax.spines[['top','right']].set_visible(False);ax.set_title(key+(' (higher is better)' if key in ['IDF1','HOTA'] else ' (lower is better)'),fontsize=11);ax.set_ylim(0,max(v+s for v,s in zip(vals,sd))*1.22)
  for i,v in enumerate(vals):ax.text(i,v+sd[i]+max(vals)*.03,f'{v:.2f}' if key in ['IDF1','HOTA'] else f'{v:.1f}',ha='center',fontsize=10)
 total=sum(s['frames'] for s in ready['sequences']);gt=sum(s['GT_rows'] for s in ready['sequences']);fig.suptitle(f'Locked second batch: DanceTrack0010 / 0014 / 0018 — {total:,} frames\nMLP bars = all 3 seed mean; whiskers = seed SD, not confidence intervals',fontsize=13);fig.tight_layout(rect=(0,0,1,.92));fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.8));width=.18
 for ax,key in zip(axes,['IDF1','HOTA']):
  for i,group in enumerate(['IoU_KF','Appearance_only','V29_uniform','V31_rollout_data']):
   rr=[next(r for r in rows if r['sequence']==seq and r['group']==group) for seq in plan['selected_sequences']];ax.bar([j+(i-1.5)*width for j in range(3)],[float(r[key]) for r in rr],width,label=labels[i].replace('\n',' '),color=colors[i])
  ax.set_xticks(range(3),[s[-4:] for s in plan['selected_sequences']]);ax.set_title(key+' by sequence');ax.spines[['top','right']].set_visible(False);ax.set_ylim(bottom=0)
 axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'per_scene.png',dpi=170);plt.close(fig)
 def table(data):
  cols=['sequence','group']+keys;s='<div class="scroll"><table><tr>'+''.join('<th>'+k+'</th>' for k in cols)+'</tr>'
  for r in data:s+='<tr>'+''.join('<td>'+html.escape(r[k] if k in ['sequence','group'] else f'{float(r[k]):.3f}')+'</td>' for k in cols)+'</tr>'
  return s+'</table></div>'
 notes=[]
 for d in deltas:notes.append(f"<li>{d['group']} နှင့် {d['reference']}: IDF1 {d['IDF1']:+.3f} points၊ HOTA {d['HOTA']:+.3f} points၊ IDSW {d['IDSW']:+.2f}၊ Frag {d['Frag']:+.2f}၊ FN {d['FN']:+.2f}၊ FP {d['FP']:+.2f}။</li>")
 wins=[]
 for group in ['V29_uniform','V31_rollout_data']:
  for ref in ['IoU_KF','Appearance_only']:
   both=[];mixed=[]
   for seq in plan['selected_sequences']:
    a=next(r for r in rows if r['group']==group and r['sequence']==seq);b=next(r for r in rows if r['group']==ref and r['sequence']==seq)
    if all(float(a[k])>float(b[k]) for k in ['IDF1','HOTA']):both.append(seq[-4:])
    else:mixed.append(seq[-4:])
   wins.append(f'<li>{group} သည် {ref} ထက် IDF1 နှင့် HOTA နှစ်ခုလုံးမြင့်သော scene များ: '+(', '.join(both) if both else 'မရှိ')+'။ နှစ်ခုလုံးမတိုးသော scene များ: '+(', '.join(mixed) if mixed else 'မရှိ')+'။</li>')
 prior=[]
 for group in ['IoU_KF','Appearance_only','V29_uniform','V31_rollout_data']:
  a=next(r for r in old if r['sequence']=='COMBINED_SEQ' and r['group']==group);b=next(r for r in combined if r['group']==group);prior.append(f"<tr><td>{group}</td><td>{float(a['IDF1']):.3f}</td><td>{float(b['IDF1']):.3f}</td><td>{float(a['HOTA']):.3f}</td><td>{float(b['HOTA']):.3f}</td></tr>")
 summary=f'<p>Frames {total:,} / GT boxes {gt:,} / trackers ၈ ခု × scenes ၃ ခု = full-sequence evaluations ၂၄ ခုဖြစ်ပါသည်။</p>'
 finding='<h2>ဤ batch ၏ အဓိကကောက်ချက်</h2><p class="note"><b>Appearance-only က combined IDF1/HOTA အမြင့်ဆုံးဖြစ်သည်။ MLP သည် scene အသစ်တိုင်းမှာ ဆက်ကောင်းမလာပါ။</b> V29 သည် Appearance-only ထက် IDF1 −1.785 points၊ HOTA −3.119 points ကျသည်။ သို့သော် IDSW 675 → 320.333၊ Frag 745 → 557.667၊ FN 4,825 → 4,360.333 သို့ လျော့သည်။ FP က 1,511 → 2,545.333 တိုးသည်။</p><p>ယခင် batch တွင် V29 သည် Appearance-only ထက် IDF1 +5.209 / HOTA +2.236 points ကောင်းခဲ့သော်လည်း ယခု batch တွင် ကျဆင်းသည်။ ထို့ကြောင့် learned MLP ၏ အကျိုးသည် scene အခြေအနေပေါ် မူတည်နေပြီး consistent external improvement ကို မအတည်ပြုနိုင်သေးပါ။</p><p><b>Scene 0010 နှင့် 0014:</b> Appearance-only က IDF1 နှင့် HOTA နှစ်ခုလုံးတွင် neural systems ထက်မြင့်သည်။ <b>Scene 0018:</b> IoU baseline က အမြင့်ဆုံးဖြစ်ပြီး V29 သည် Appearance-only ထက်သာ ကောင်းသည်။ ဤအချက်ကိုကြည့်ပြီး scene တစ်ခုစီအတွက် tracker ရွေးပေါင်းထားခြင်း မလုပ်ပါ။</p><p>IDSW သည် ဒေသတွင်း identity ပြောင်းသည့် event အရေအတွက်ဖြစ်ပြီး IDF1 သည် sequence တစ်ခုလုံး၏ identity consistency ကို အကဲဖြတ်သည်။ ထို့ကြောင့် IDSW နည်းသော်လည်း IDF1 ပိုနိမ့်နိုင်သည်။ HOTA တွင် detection နှင့် association နှစ်ခုလုံး ပါဝင်သည်။ ယခု aggregate ကိန်းများတစ်ခုတည်းက exact failure mechanism ကို မသက်သေပြသေးပါ။</p>'
 page='''<!doctype html><html lang="my"><meta charset="utf-8"><title>DanceTrack next scenes</title><style>body{font-family:system-ui,sans-serif;line-height:1.9;background:#f2f6fa;color:#26394d;max-width:1200px;margin:30px auto;padding:20px}article{background:white;border-radius:20px;padding:30px}h1,h2{color:#206c76}.note{background:#e8f3f5;padding:18px;border-radius:12px}img{width:100%}table{border-collapse:collapse;font-size:13px;white-space:nowrap}th,td{padding:10px;border-bottom:1px solid #dce5ec;text-align:right}th{background:#edf4f7}.scroll{overflow:auto}</style><article><h1>နောက်ထပ် scene ၃ ခု — DanceTrack0010 / 0014 / 0018</h1>'''+summary+finding+'''<p class="note">မူလ reserve မှ အမည်အစဉ်အတိုင်း နောက် ၃ ခုကို images/GT/results မကြည့်မီ ရွေးထားသည်။ Model/checkpoint/threshold/lifecycle ကို ယခင် batch နှင့် တူတူထားသည်။ ဒီ batch တွင် Appearance-only control ကိုပါ ရလဒ်မကြည့်မီ သတ်မှတ်ထားသည်။ Training သို့မဟုတ် tuning မလုပ်ထားပါ။</p><h2>စနစ် ၄ မျိုး နှိုင်းယှဉ်ခြင်း</h2><img src="comparison.png" alt="Four-system comparison">'''+table(combined)+'''<p>V29/V31 တစ်မျိုးစီသည် seeds ၃ ခု၏ mean ဖြစ်ပြီး counts တွင် ဒဿမပါနိုင်ပါသည်။ IoU နှင့် Appearance-only သည် deterministic control များဖြစ်သည်။ Error bars သည် seed SD ဖြစ်ပြီး confidence interval မဟုတ်ပါ။</p><h2>ဘယ်လောက်ကွာသလဲ?</h2><ul>'''+''.join(notes)+'''</ul><h2>Scene တစ်ခုချင်း</h2><img src="per_scene.png" alt="Per-scene IDF1 and HOTA">'''+table([r for r in rows if r['sequence']!='COMBINED_SEQ'])+'''<ul>'''+''.join(wins)+'''</ul><h2>မူလ batch နှင့် ယခု batch</h2><table><tr><th>System</th><th>Batch1 IDF1</th><th>Batch2 IDF1</th><th>Batch1 HOTA</th><th>Batch2 HOTA</th></tr>'''+''.join(prior)+'''</table><p>Batch1 သည် 0004/0005/0007၊ Batch2 သည် 0010/0014/0018 ဖြစ်သည်။ Scene difficulty မတူသောကြောင့် absolute score ကွာခြားမှုကို model ပြောင်းလဲတိုးတက်မှုဟု မဆိုပါ။ Batch1 ၏ Appearance-only သည် post-hoc diagnostic ဖြစ်ပြီး Batch2 တွင် ကြိုတင်သတ်မှတ်ထားသော control ဖြစ်သည်။ Batch နှစ်ခု၏ IDF1/HOTA ကို ပျမ်းမျှယူ၍ 6-scene combined score ဟု မခေါ်ပါ။</p><h2>ရလဒ်ကို မှန်ကန်စွာ နားလည်ရန်</h2><p>Appearance-only နှင့် V29/V31 တွင် detections၊ OSNet၊ prior၊ Kalman၊ matching gates၊ lifecycle တူသည်။ Learned pair/no-match residual ထည့်ခြင်းနှင့် ထိုဆုံးဖြတ်ချက်များကြောင့် ဆက်ဖြစ်လာသော rollout ပြောင်းလဲမှုကို နှိုင်းခြင်းဖြစ်သည်။ IoU baseline မှ neural system သို့ ကွာခြားမှုမှာ Appearance + matching/rejection + MLP တို့ပါသောကြောင့် တိုးတက်မှုအားလုံးကို MLP တစ်ခုတည်းကြောင့်ဟု မဆိုပါ။</p><p>ဤ batch သည် DanceTrack public validation မှ small subset ဖြစ်ပြီး official hidden test/full benchmark မဟုတ်ပါ။ ကိုယ်ပိုင် tracker နှင့် လက်ရှိ frozen detector/OSNet ကို စမ်းခြင်းဖြစ်ပြီး official ByteTrack performance မဟုတ်ပါ။ Statistical significance မစစ်ထားပါ။ ရလဒ်ကိုကြည့်ပြီး architecture/threshold ရွေးပါက ဤ scenes သည် development data ဖြစ်သွားမည်။ မသုံးရသေးသော reserve ၁၉ ခုကို ထားရှိထားသည်။</p><h2>Verification</h2><p>Archive publisher checksum နှင့် extracted file CRC၊ GT/frame completeness၊ model/source/plan locks၊ same cache hashes၊ full frame inventories နှင့် predictor output hashes ကို စစ်ထားသည်။ Full-sequence TrackEval HOTA/CLEAR/Identity ကို သုံးပြီး combine_sequences ဖြင့် ပေါင်းသည်။ Identity TP ကို သီးခြား assignment ဖြင့် ၂၄ ခုလုံး ပြန်စစ်ထားသည်။ CLEAR frame totals လည်း ကိုက်ညီသည်။</p><p><a href="metrics.csv">Scene/seed တစ်ခုချင်း CSV</a> · <a href="combined_metrics.csv">Combined seed CSV</a> · <a href="means.csv">Means နှင့် SD</a> · <a href="deltas.json">ကွာခြားချက်များ</a> · <a href="final_verification.json">Final verification</a> · <a href="holdout_plan.json">Frozen plan</a></p></article></html>'''
 (OUT/'report_my.html').write_text(page);print(json.dumps(combined,indent=2))
if __name__=='__main__':main()
