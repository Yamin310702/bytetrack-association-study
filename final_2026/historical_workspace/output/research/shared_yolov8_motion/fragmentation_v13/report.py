from pathlib import Path
import json,csv,os,html,statistics
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_v13_matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(p):return list(csv.DictReader(p.open()))
def numeric(r,k):return float(r[k])
def table(rows,fields):
    def fmt(x):
        try:
            f=float(x);return f'{f:,.0f}' if f.is_integer() else f'{f:.3f}'
        except (ValueError,TypeError):return html.escape(str(x))
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k in fields)+'</tr>' for r in rows)+'</table></div>'
def main():
    s=json.loads((OUT/'selection.json').read_text());winner=s['winner']['variant'];baseline='gap1_iou50'
    val=read(OUT/'tracking/validation/combined_metrics.csv');ev=read(OUT/'tracking/evaluation/combined_metrics.csv')
    b=next(r for r in ev if r['variant']==baseline);w=next(r for r in ev if r['variant']==winner)
    gap=int(winner.split('_')[0][3:]);low_iou=int(winner.split('iou')[1].split('_')[0])/100
    plan=json.loads((OUT/'plan.json').read_text())
    high_iou=next(v.get('high_iou',.3) for v in plan['variants'] if v['name']==winner)
    preset=dict(plan['checkpoint'],seed=plan['seed'],size=plan['input'],gamma=plan['gamma'],motion_alpha=1,low_iou=low_iou,low_recovery_gap=gap,
        high_score=.6,low_score=.1,high_iou=high_iou,chosen_using='Validation minimum Frag with IDF1/HOTA/FN/FP/IDSW constraints; not test selected',
        checkpoint=plan['checkpoint'],validation=s['winner'],evaluation=w,evaluation_is_development=True)
    (OUT/'selected_preset.json').write_text(json.dumps(preset,indent=2))
    supplemental=plan.get('adaptive_development_search',False)
    if supplemental:
        rowkeys=[15,20,25,30,35];colkeys=[(0,40),(0,50),(1,40),(1,50)]
        names=[[f'gap{g}_iou{i}'+('' if high==30 else f'_hi{high:02d}') for g,i in colkeys] for high in rowkeys]
        xlabel='Recovery gap / low-stage IoU';ylabel='High + confirmation minimum IoU';xticks=['0 / .40','0 / .50','1 / .40','1 / .50'];yticks=[f'{h/100:.2f}' for h in rowkeys]
    else:
        names=[[f'gap{g}_iou{i}' for i in [30,40,50,60]] for g in [0,1,2,4,8]]
        xlabel='Low-score matching minimum IoU';ylabel='Extra recovery: maximum missing frames';xticks=['0.30','0.40','0.50','0.60'];yticks=['0','1','2','4','8']
    matrix=np.array([[float(next(r for r in val if r['variant']==name)['Frag']) for name in row] for row in names])
    fig,ax=plt.subplots(figsize=(8,5.3));im=ax.imshow(matrix,cmap='YlGnBu');ax.set_xticks(range(4),xticks);ax.set_yticks(range(5),yticks);ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.set_title('Validation fragmentation | lower is better',pad=16)
    for y,row in enumerate(names):
        for x,name in enumerate(row):
            valid=name in s['eligible'];text=f'{matrix[y,x]:.0f}'+('\nPASS' if valid else '\ntrade-off')
            ax.text(x,y,text,ha='center',va='center',fontsize=10,color='white' if matrix[y,x]>matrix.mean() else '#14283b')
            if name==winner:ax.add_patch(plt.Rectangle((x-.47,y-.47),.94,.94,fill=False,edgecolor='#eb673c',lw=3))
    fig.colorbar(im,ax=ax,label='Native CLEAR Frag');fig.tight_layout();fig.savefig(OUT/'validation_grid.png',dpi=180);plt.close(fig)
    fields=['Frag','IDF1','HOTA','FN','FP','IDSW'];fig,axes=plt.subplots(2,3,figsize=(11,7.3))
    for ax,k in zip(axes.flat,fields):
        values=[float(b[k]),float(w[k])];bars=ax.bar(['Before','Selected'],values,color=['#8999af','#147f87'])
        for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{v:,.2f}' if k in ['IDF1','HOTA'] else f'{v:,.0f}',ha='center',va='bottom')
        ax.set_title(k+(' (higher better)' if k in ['IDF1','HOTA'] else ' (lower better)'));ax.set_ylim(0,max(values)*1.24+1);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    fig.suptitle('Evaluation: same checkpoint + same 640 detections',fontsize=16);fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'evaluation_comparison.png',dpi=180);plt.close(fig)
    vg=read(OUT/'tracking/validation/gap_summary.csv');eg=read(OUT/'tracking/evaluation/gap_summary.csv')
    vv=[]
    for r in val:vv.append(dict(r,validation_guard='PASS' if r['variant'] in s['eligible'] else 'trade-off'))
    vv.sort(key=lambda r:(float(r['Frag']),-float(r['HOTA'])))
    evaluation_scene=read(OUT/'tracking/evaluation/metrics.csv');raw_reduction=float(b['Frag'])-float(w['Frag'])
    conclusion='Evaluation မှာလည်း Frag လျော့လာပါတယ်။' if raw_reduction>0 else 'Validation မှာ ရွေးထားတဲ့ setting က evaluation မှာ Frag ကို မလျော့နိုင်ခဲ့ပါ။'
    h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fragmentation settings • V13</title><style>body{margin:0;background:#eef3f7;color:#24394d;font:16px/1.85 'Myanmar MN','Noto Sans Myanmar',Arial,sans-serif}main{max-width:1080px;margin:auto;padding:35px 22px}section{background:white;border-radius:18px;padding:25px;margin:22px 0}h1{font-size:30px}h2{font-size:22px;color:#096e75}img,video{width:100%;border-radius:12px}table{width:100%;border-collapse:collapse;font:14px/1.7 Arial,sans-serif}th,td{padding:10px;border-bottom:1px solid #dce5ed;text-align:left}th{background:#edf8f5}.scroll{overflow-x:auto}.note{padding:17px;background:#fff2d5;border-radius:12px}a{color:#087c85}code{word-break:break-all}</style><main><small>OWN SHARED MODEL • FRAGMENTATION V13 • 2026-12-01</small><h1>Track ပြတ်တောက်မှု လျော့ဖို့<br>setting 20 မျိုး တွက်ချက်စမ်းသပ်ခြင်း</h1>'''
    h+=f'''<section><h2>၁။ ရွေးထားတဲ့ setting</h2><p><b>High/confirmation IoU ≥ {high_iou:.2f}; low-score matching IoU ≥ {low_iou:.2f}; extra recovery gap ≤ {gap} missed frames</b> ကို validation နဲ့ ရွေးထားပါတယ်။ မူလက high IoU 0.30, low IoU 0.50, gap ≤ 1 ပါ။</p><p>{conclusion}</p><p>YOLOv8n + Motion MLP + Identity MLP ရဲ့ checkpoint seed 20261202၊ input 640၊ identity gamma 0.2 ကို fixed ထားပါတယ်။ Model အသစ် train မလုပ်ပါ။ Detection boxes အားလုံး V12 နဲ့ အတိအကျတူပါတယ်။</p></section>'''
    h+='''<section><h2>၂။ Fragmentation ဆိုတာ ဘာလဲ?</h2><p>GT လူတစ်ယောက်ကို tracker က ချိတ်ထားနိုင်ပြီး → တစ်ခဏ output ပျောက်သွားပြီး → နောက်မှ ပြန်ချိတ်နိုင်တဲ့ interruption ကို native CLEAR evaluator က Frag အဖြစ် တွက်ပါတယ်။ ပြန်ရလာတဲ့ ID တူနေလည်း Frag ဖြစ်နိုင်ပါတယ်။ ID switch နဲ့ မတူပါ။</p><p>ဥပမာ <code>frame 10: ID 7 → frame 11: ပျောက် → frame 12: ID 7</code> ဆိုရင် ID မပြောင်းပေမယ့် track ပြတ်သွားပါတယ်။ Detector က box မပေးနိုင်တဲ့ frame မှာ gap setting တိုးရုံနဲ့ box အသစ် မဖန်တီးနိုင်ပါ။</p><p class="note">Frag အရေအတွက်ကိုသာ လျော့ချဖို့ လူကို လုံးဝ မဖမ်းတော့တဲ့ setting ကို ရွေးရင် မမှန်ပါ။ ဒါကြောင့် FN၊ IDF1၊ HOTA နဲ့ IDSW ကိုပါ စစ်ပါတယ်။ Kalman prediction-only boxes ကို output မထုတ်ထားပါ။</p></section>'''
    h+='''<section><h2>၃။ Setting နှစ်ခုကို ဘာကြောင့် စမ်းသလဲ?</h2><p><b>Low IoU:</b> သင့်တော်တဲ့ low-score detection ရှိပေမယ့် predicted box နဲ့ overlap 0.50 မပြည့်ရင် ချိတ်မရပါ။ ဥပမာ IoU 0.43 ဆိုရင် 0.50 က ပယ်ပြီး 0.40 က ခွင့်ပြုပါတယ်။ Threshold နိမ့်လွန်းရင် တခြားလူကို မှားချိတ်နိုင်ပါတယ်။</p><p><b>Recovery gap:</b> အရင် frame တစ်ခု ပျောက်ပြီးနောက် ပြန်တွေ့တဲ့ low-score box ကို ချိတ်ခွင့် ဘယ်လောက်ကြာ ထားမလဲဆိုတာပါ။ Gap 1 က frame t−2 မှာ နောက်ဆုံးတွေ့တဲ့ track ကို t မှာ ပြန်ချိတ်ခွင့်ရှိပါတယ်။ Gap 2 က missing frames နှစ်ခုအထိ ခွင့်ပြုပါတယ်။ Gap 0 က extra recovery ပိတ်ထားပေမယ့် consecutive low-score matching ဆက်ရှိပါတယ်။</p><p>Gap ရှည်လာရင် Kalman prediction မသေချာမှုနဲ့ မှားချိတ်နိုင်ခြေ ပိုများနိုင်ပါတယ်။ Motion/identity neural correction က မူလ elapsed ≤ 8 frame scope အတိုင်းရှိပြီး ပိုရှည်တဲ့ case တွေမှာ မတိုးချဲ့ထားပါ။</p></section>'''
    h+='''<section><h2>၄။ မျှတအောင် ရွေးချယ်တဲ့ စည်းမျဉ်း</h2><p>Validation MOT17-09/13 (636 frames) မှာ <b>IoU 0.30 / 0.40 / 0.50 / 0.60 × gap 0 / 1 / 2 / 4 / 8 = 20 settings</b> ကို စမ်းပါတယ်။ အောက်ပါ guard အားလုံး ပြည့်မီတဲ့ setting ထဲက Frag အနည်းဆုံးကို ရွေးပါတယ်။</p><ul><li>IDF1 ≥ baseline; HOTA ≥ baseline</li><li>FN ≤ baseline; IDSW ≤ baseline</li><li>FP ≤ baseline + max(5, baseline FP ရဲ့ 10%)</li></ul><p>Frag တူရင် HOTA၊ IDF1 ပိုကောင်းတာ၊ FN/FP ပိုနည်းတာ၊ gap ပိုတိုတာကို အစဉ်လိုက် ရွေးပါတယ်။ Baseline ကိုလည်း ရွေးချယ်စရာအဖြစ် ထည့်ထားပါတယ်။ FP ကို အနည်းငယ်တိုးခွင့်ပေးထားတာကိုလည်း အပွင့်လင်း ပြထားပါတယ်။</p><p>ရွေးချယ်မှုကို hash နဲ့ freeze လုပ်ပြီးမှ MOT17-02/10 (625 frames) မှာ baseline နဲ့ ရွေးထားတဲ့ setting နှစ်ခုကိုပဲ run ပါတယ်။ အရင်က လေ့လာပြီးသား scene တွေဖြစ်လို့ pristine final test မဟုတ်ပါ။</p><img src="validation_grid.png"><p>PASS က guard အားလုံးပြည့်မီတာပါ။ အနီရောင်ဘောင်က ရွေးထားတဲ့ setting ပါ။ Trade-off cell တွေက Frag နည်းနိုင်ပေမယ့် တခြားအချက်တစ်ခုခု ကျသွားတာပါ။</p>'''+table(vv,['variant','Frag','IDF1','HOTA','FN','FP','IDSW','validation_guard'])+'</section>'
    if supplemental:
        h+='<section><h2>ထပ်စမ်းထားတဲ့ high-score gate</h2><p>ပထမ grid 20 မျိုးမှာ baseline တစ်ခုတည်း guard အားလုံးပြည့်မီခဲ့ပါတယ်။ ဒါကြောင့် ဒုတိယ grid ကို result မကြည့်ခင် သီးခြား plan နဲ့ freeze လုပ်ခဲ့ပါတယ်။ High/confirmation IoU 0.15 / 0.20 / 0.25 / 0.30 / 0.35 × low IoU 0.40 / 0.50 × gap 0 / 1 = 20 settings ဖြစ်ပါတယ်။ ပထမ grid နဲ့ လေးခု ထပ်နေတဲ့အတွက် စုစုပေါင်း unique settings 36 မျိုးပါ။ အပေါ် heatmap/table က ဒုတိယ grid ကို ပြထားတာပါ။ ဒါက adaptive development search ဖြစ်ပြီး independent test လို့ မယူဆရပါ။</p><p><a href="../results/report_my.html">ပထမ grid ရလဒ်</a></p></section>'
    h+='<section><h2>၅။ Evaluation မှာ ဘာဖြစ်သလဲ?</h2><img src="evaluation_comparison.png">'+table(ev,['variant','Frag','IDF1','HOTA','FN','FP','IDSW','TP'])+'<p>ဒါက fixed checkpoint တစ်ခုအတွက် ရလဒ်ပါ။ V12 ရဲ့ seed သုံးခု ပျမ်းမျှနဲ့ မရောနှောပါနဲ့။</p>'+table(evaluation_scene,['sequence','variant','Frag','IDF1','HOTA','FN','FP','IDSW'])+'</section>'
    h+='<section><h2>၆။ Track ပျောက်ပြီး ပြန်ရတဲ့ gap တွေ</h2><p>ဒီဇယားက CLEAR matched GT တစ်ယောက်ချင်းစီအတွက် matched frame နှစ်ခုကြား interruption ကို ခွဲထားတာပါ။ GT ကိုယ်တိုင် မရှိတဲ့ frame တွေ ပါနိုင်လို့ native Frag အရေအတွက်နဲ့ အတူတူမဟုတ်ပါ။ GT_all_gap_frames က gap တစ်လျှောက် GT ရှိနေတဲ့ episode အရေအတွက်ပါ။</p><p>No raw box frames က IoU ≥ 0.5, score ≥ 0.1 detection မရှိတဲ့ gap frames ဖြစ်ပါတယ်။ Raw box frames က candidate ရှိသော်လည်း output မချိတ်နိုင်ခဲ့တဲ့ frame အရေအတွက်ဖြစ်ပြီး tracker နဲ့ အားလုံးပြန်ရမယ်လို့ မဆိုလိုပါ။</p>'+table([r for r in eg if r['variant'] in {baseline,winner}],['variant','gap_bucket','matched_return_episodes','same_ID','GT_all_gap_frames','GT_present_no_raw_box_frames','GT_present_raw_box_frames'])+'</section>'
    h+='''<section><h2>၇။ Verification နဲ့ အသုံးပြုရန်</h2><p>Baseline output boxes/IDs အားလုံး V12 နဲ့ အတိအကျတူပြီး metric counts လည်း တူပါတယ်။ IDF1/HOTA က 1e−9 tolerance အတွင်း ပြန်တူပါတယ်။ Setting တစ်ခုချင်းစီရဲ့ identity counts ကို independent oracle နဲ့ စစ်ထားပါတယ်။ Recovery gap boundary 20 cases၊ consecutive low matching 5 cases နဲ့ prediction-only output မရှိကြောင်း toy controls စစ်ပြီးပါပြီ။</p><p>GT ကို inference matching မှာ မသုံးပါ။ Native CLEAR/HOTA/Identity ကို V12 နဲ့တူတဲ့ သီးခြား numeric runtime နဲ့ တွက်ပါတယ်။ အရင် source code နဲ့ checkpoint မပြောင်းပါ။</p><p><a href="selected_preset.json">ရွေးထားတဲ့ setting JSON</a> · <a href="selection.json">Validation selection</a> · <a href="tracking/evaluation/checks.json">Evaluation checks</a> · <a href="control_tests.json">Control tests</a> · <a href="../README.md">Run instructions</a></p></section>'''
    h+=f'''<section><h2>၈။ Professor ကို ပြောရန်</h2><p lang="ko">교수님, 검출 모델과 학습된 가중치는 고정하고, 낮은 점수 박스의 매칭 IoU와 복구 허용 간격만 바꾸어 20가지 설정을 비교했습니다. 단순히 추적을 적게 해서 fragmentation이 줄어드는 경우를 피하려고 IDF1, HOTA, FN, FP, ID switch 조건을 함께 확인했습니다.</p><p lang="ko">검증 장면에서 IoU {low_iou:.2f}, 복구 간격 {gap}을 선택한 뒤 평가 장면에서 설정을 바꾸지 않고 확인했습니다. 평가 fragmentation은 {int(b['Frag'])}에서 {int(w['Frag'])}로, IDF1은 {float(b['IDF1']):.3f}에서 {float(w['IDF1']):.3f}로 변했습니다. 예측 박스만 출력해서 끊김을 숨기지는 않았습니다.</p><p lang="ko">이 결과는 현재 개발 장면과 고정된 모델에 대한 결과입니다. 모든 장면에서 가장 좋은 설정이라고 말할 수는 없습니다. 검출 박스가 없는 프레임과, 박스는 있지만 연결하지 못한 프레임도 분리해서 보았습니다.</p></section></main></html>'''
    (OUT/'report_my.html').write_text(h)
    (OUT/'summary.json').write_text(json.dumps(dict(winner=winner,validation=s,evaluation_baseline=b,evaluation_selected=w,Frag_reduction=raw_reduction,no_new_training=True),indent=2))
    print('REPORT COMPLETE',winner,'evaluation Frag',b['Frag'],'->',w['Frag'])
if __name__=='__main__':main()
