"""Portable Burmese report, all 26 cases and quantitative source-frame figures."""
import base64,csv,html,json,os
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
OUT=HERE/'results/every_frame_audit/lost26_cases'
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'results/every_frame_audit/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'


def drawbox(ax,b,color,label,ls='-'):
    if b is None:return
    x,y,r,bot=b
    ax.add_patch(Rectangle((x,y),r-x,bot-y,fill=False,color=color,lw=2,ls=ls))
    ax.text(x,y-3,label,color=color,fontsize=8,va='bottom',bbox=dict(facecolor='black',alpha=.7,edgecolor='none',pad=1))


def main():
    geo=json.loads((OUT/'case_geometry.json').read_text())
    checks=json.loads((OUT/'checks.json').read_text())
    rows=list(csv.DictReader((OUT/'confirmation_26.csv').open()))
    geometry_rows=list(csv.DictReader((OUT/'geometry_decomposition.csv').open()))
    geometry_table=table(['Case / scene / frame','Predicted width × height','Detection width × height','Actual IoU','IoU: same predicted center + last observed size'],[[q['case_id']+' / '+q['sequence']+' / '+q['original_frame'],f"{float(q['predicted_width']):.1f} × {float(q['predicted_height']):.1f}",f"{float(q['detection_width']):.1f} × {float(q['detection_height']):.1f}",f"{float(q['actual_prediction_IoU']):.3f}",f"{float(q['prediction_center_last_observed_size_IoU']):.3f}"] for q in geometry_rows if q['case_id'] in ['L05','L18']])
    bycase={q['case_id']:q for q in rows}
    (OUT/'figures').mkdir(exist_ok=True)
    gallery=[];image_checks=[]
    for case in bycase:
        phases={q['phase']:q for q in geo if q['case_id']==case}
        a,b=phases['birth'],phases['confirmation']
        scene=b['sequence'];old=b['old_track_id'];new=b['new_track_id'];gt=b['target_GT']
        frames=[b['old_last_seen_original'],a['original_frame'],b['original_frame']]
        source=[]
        for frame in frames:
            path=Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{frame:06d}.jpg'
            assert path.exists(),path
            with Image.open(path) as im:source.append(np.array(im.convert('RGB')))
        height,width=source[0].shape[:2]
        boxes=[b['lastbox'],a['prediction'],a['chosen_box'],b['prediction'],b['chosen_box']]
        boxes += [x for x in [a['target_box'],b['target_box'],b['last_seen_target_box']] if x is not None]
        left=max(0,min(x[0] for x in boxes)-35);right=min(width,max(x[2] for x in boxes)+35)
        top=max(0,min(x[1] for x in boxes)-35);bottom=min(height,max(x[3] for x in boxes)+35)
        assert right>left and bottom>top
        fig,axes=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
        for ax,img in zip(axes,source):
            ax.imshow(img);ax.set_xlim(left,right);ax.set_ylim(bottom,top);ax.axis('off')
        axes[0].set_title(f'Old T{old}: last observation\nOriginal frame {frames[0]}',fontsize=10)
        drawbox(axes[0],b['last_seen_target_box'],'#00e59a',f'GT{gt}')
        drawbox(axes[0],b['lastbox'],'#ffb22c',f'T{old} last measurement')
        for ax,q,label in [(axes[1],a,'New ID born (tentative)'),(axes[2],b,'New ID confirmed / IDSW')]:
            ax.set_title(f'{label}\nOriginal {q["original_frame"]}; old-pred / box IoU {q["old_prediction_chosen_IoU"]:.3f}',fontsize=10)
            drawbox(ax,q['target_box'],'#00e59a',f'GT{gt}')
            drawbox(ax,q['prediction'],'#ff526a',f'Old T{old} prediction','--')
            drawbox(ax,q['chosen_box'],'#68c7ff',f'New T{new} detection')
        fig.suptitle(f'{case} | {scene} | GT{gt}: T{old} -> T{new} | high-stage IoU gate = 0.30',fontsize=13)
        image_path=OUT/'figures'/(case+'.jpg');fig.savefig(image_path,dpi=120,pil_kwargs={'quality':88});plt.close(fig)
        encoded=base64.b64encode(image_path.read_bytes()).decode()
        q=bycase[case]
        text=f"Old T{old} last CLEAR GT: {q['old_last_CLEAR_GT']}; last update: {q['old_last_update_outcome']}; missed frames before confirmation: {q['missed_frames_before']}."
        gallery.append(f'<details id="{case}"><summary>{case} · {scene} · frame {b["original_frame"]} · GT{gt}: T{old} → T{new}</summary><p>{html.escape(text)}</p><img alt="{case}: actual source frames and quantitative box overlays" src="data:image/jpeg;base64,{encoded}"></details>')
        image_checks.append(dict(case_id=case,source_frames=frames,ROI=[left,top,right,bottom],actual_source_images=True))
    display=[]
    for q in rows:
        display.append([q['case_id'],q['sequence'].replace('MOT17-','').replace('-FRCNN',''),q['original_frame'],
            q['target_GT'],'T'+q['old_track_id']+' → T'+q['new_track_id'],q['missed_frames_before'],
            f"{float(q['old_prediction_chosen_IoU']):.3f}",f"{float(q['old_lastbox_chosen_IoU']):.3f}",
            q['old_last_CLEAR_GT'],q['old_last_update_outcome']])
    full=table(['Case','Scene','Original frame','GT','Old → new ID','Missed frames','Prediction/box IoU','Last-box/box IoU','Old ID last GT','Old ID last update'],display)
    scene_table=table(['Scene','Cases','Original confirmation frames'],[[s,n,', '.join(q['original_frame'] for q in rows if q['sequence']==s)] for s,n in checks['counts_by_scene'].items()])
    last_updates=Counter(q['old_last_update_outcome'] for q in rows)
    doc=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lost-track 26 case analysis</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1200px;margin:auto;padding:30px;color:#192f43;background:#fafbfd;line-height:1.95;font-size:15px}}h1,h2{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:34px}}table{{border-collapse:collapse;width:100%;font-size:12px;line-height:1.65;background:white}}th,td{{border:1px solid #d6e0e8;padding:9px;text-align:left}}th{{background:#eaf0f6}}.scroll{{overflow-x:auto}}img{{width:100%;height:auto}}details{{border:1px solid #d6e0e8;margin:12px 0;padding:12px;background:white}}summary{{cursor:pointer;font-weight:600}}.muted{{color:#596c7c}}code{{background:#eaf0f6;padding:3px}}</style>
<h1>ID အဟောင်း lost ဖြစ်နေသေးသော ဖြစ်ရပ် ၂၆ ခု</h1>
<p class="muted">28 November 2026 · E2 margin 0.10 · seven previously inspected MOT17 half-validation windows</p>
<p><strong>၂၆ ခုလုံး ရှာတွေ့ပြီး track အသစ်စဖန်တီးချိန်နှင့် confirm ဖြစ်ချိန် နှစ်ခုလုံးကို ပြန်စစ်ထားပါတယ်။</strong> ဒါက IDSW ၂၆ ဖြစ်ရပ်ဖြစ်ပြီး မတူညီသောလူ ၂၆ ယောက် သို့မဟုတ် track ၂၆ ခုဟု မဆိုလိုပါ။</p>
<h2>၁။ ဘယ် scene၊ ဘယ် frame တွေလဲ?</h2>{scene_table}
<h2>၂။ ID အဟောင်းနဲ့ ဘာကြောင့် မချိတ်နိုင်သလဲ?</h2>
<p>ဖြစ်ရပ် ၂၆ ခုလုံး၏ birth frame နှင့် confirmation frame စုစုပေါင်း ၅၂ ခုမှာ <strong>old prediction နှင့် new-ID ရွေးသော high-score detection တို့၏ IoU သည် 0.30 မမီပါ။</strong> Old ID သည် retention buffer အတွင်း confirmed track အဖြစ် high-score pool ထဲ ဝင်ခွင့်ရှိနေပါတယ်။ Detection ကလည်း high-score ဖြစ်ပါတယ်။ သို့သော် အဲဒီ track–box edge သည် IoU gate မမီလို့ assignment က ရွေးလို့မရပါ။</p>
<p>အစီအစဉ်မှာ — <code>old prediction / high box IoU &lt; 0.30 → high matching မရ → leftover high box မှ tentative ID အသစ် → နောက် frame မှာ confirm → evaluator က IDSW မှတ်</code> ဖြစ်ပါတယ်။ Confirmation လုပ်ခြင်းက အဲဒီ frame မှာ IDSW ပေါ်လာသောနေရာဖြစ်ပြီး ပြဿနာစသောနေရာဟု မသတ်မှတ်ပါ။</p>
<h2>၃။ အားလုံးကို Kalman တစ်ခုတည်းကြောင့်လို့ မပြောနိုင်ပါ</h2>
<ul><li>၆ ဖြစ်ရပ်မှာ old ID ၏ နောက်ဆုံး CLEAR-matched GT သည် ယခု target GT နှင့် မတူတော့ပါ။ အရင်က identity association လမ်းလွဲနေခြင်းကိုလည်း စစ်ရန်လိုပါတယ်။</li>
<li>{last_updates['CLEAR_FP']} ဖြစ်ရပ်မှာ old track ၏ နောက်ဆုံး measurement update သည် offline CLEAR evaluation အရ FP ဖြစ်ပါတယ်။ ဒါက background box ဟု အလိုအလျောက်မဆိုလိုပါ။ Localization၊ one-to-one conflict၊ အခြား evaluated GT နှင့် မချိတ်နိုင်ခြင်းတို့လည်း ပါနိုင်ပါတယ်။</li>
<li>Confirmation frame မှာ prediction အစား နောက်ဆုံး observed box ကိုသာ ယူလျှင် gate 0.30 မီနိုင်သော ဖြစ်ရပ် ၆ ခု ရှိပါတယ်။ ဒါက pair တစ်ခုချင်း offline gate check သာဖြစ်ပြီး IDSW ၆ ခု လျော့မယ်ဟု မသက်သေပြပါ။</li></ul>
<p>အထက်ပါအုပ်စုများသည် ထပ်နေတတ်လို့ ပေါင်း၍ ၂၆ ဟု မရေတွက်ပါ။ Matching gate မမီခြင်းက လက်ငင်း code mechanism ဖြစ်ပါတယ်။ Prediction ဘာကြောင့်လွဲသလဲဆိုသော physical/temporal cause ကို သီးခြားစစ်ရန် လိုပါတယ်။</p>
<p><strong>နေရာလွဲခြင်းအပြင် predicted box အရွယ်အစားလည်း လွဲနိုင်ပါတယ်။</strong> Current model က width/height ပြောင်းနှုန်းကိုပါ predict လုပ်ပါတယ်။ အောက်ကဖြစ်ရပ်နှစ်ခုမှာ prediction အရွယ်အစားသည် ရရှိသော detection ထက် သိသိသာသာ ကျဉ်း/တိုနေပါတယ်။</p>{geometry_table}
<p>Prediction center ကိုမပြောင်းဘဲ နောက်ဆုံး observed width/height ကို ယူသော offline geometry check မှာ gate မီလာသော ဖြစ်ရပ် ၆ ခု ရှိပါတယ်။ ဒါက last observed box တစ်ခုလုံးကို ယူလျှင် gate မီသော ၆ ခုနှင့် အုပ်စုမတူပါ။ ဒီကိန်းဂဏန်းများကို ပေါင်း၍ improvement ဟု မပြောပါ။ Actual tracker replay experiment မလုပ်ရသေးပါ။</p>
<h2>၄။ ဖြစ်ရပ် ၂၆ ခုလုံး၏ ဇယား</h2>{full}
<p>Prediction/box IoU ကို actual high-stage gate 0.30 နှင့် နှိုင်းယှဉ်ပါ။ Last-box/box IoU က နောက်ဆုံး observation ကို reference အဖြစ်ယူသော offline comparison ပါ။ Missed frames သည် <code>current_frame - last_seen - 1</code> ဖြစ်ပါတယ်။ ဒီ cases တွေမှာ 4–26 frames လွတ်ထားပြီး gap-1 margin rule ၏ scope ထက် ရှည်နေပါတယ်။</p>
<h2>၅။ Actual frames ဖြင့် တစ်ခုချင်းကြည့်ရန်</h2>
<p>အောက်က case တစ်ခုကို နှိပ်ဖွင့်ပါ။ အစိမ်း = target GT၊ လိမ္မော် = old track ၏ နောက်ဆုံး measurement၊ အနီ dashed = old prediction၊ အပြာ = ID အသစ်ယူသော detection ဖြစ်ပါတယ်။ Prediction သည် diagnostic state ဖြစ်ပြီး detector output box မဟုတ်ပါ။</p>
{''.join(gallery)}
<h2>၆။ နောက်စမ်းသင့်သော အချက်</h2>
<p>Gate ကို အားလုံးအတွက် တန်းလျှော့ခြင်းထက်၊ နောက်ဆုံး observation ကို reference ယူသော matching ကို သီးခြား ablation အဖြစ် စမ်းနိုင်ပါတယ်။ Current prediction နှင့် last observation နှစ်ခုကို နှိုင်းယှဉ်ပြီး candidate edge များ ပြောင်းသွားသလား၊ FP/IDSW trade-off ဘယ်လိုဖြစ်သလဲကို scenes အားလုံးတွင် စစ်ရပါမယ်။ ယခု ၆ ခု gate မီနိုင်ခြင်းသည် hypothesis အတွက် အထောက်အထားသာဖြစ်ပါတယ်။</p>
<h2>၇။ Verification</h2>
<p>Scenes ၇ ခုလုံးကို E2 ဖြင့် frame တိုင်း ပြန် replay လုပ်ပြီး archived outputs နှင့် byte-for-byte တူကြောင်း စစ်ထားပါတယ်။ Tracker rules၊ thresholds၊ Kalman update၊ detector cache နှင့် core source files မပြောင်းပါ။ GT ကို offline diagnosis နှင့် figure labels အတွက်သာ သုံးပါတယ်။</p>
<p class="muted">Files: selected_26.csv · confirmation_26.csv · birth_and_confirmation_trace.csv · target_support_candidates.csv · geometry_decomposition.csv · geometry_checks.json · case_geometry.json · checks.json · figures/L01.jpg … L26.jpg</p>
</html>'''
    (OUT/'report_lost26_my.html').write_text(doc)
    (OUT/'render_checks.json').write_text(json.dumps(dict(cases=len(image_checks),figure_panels=78,all_sources_exist=True,images=image_checks),indent=2))
    print(OUT/'report_lost26_my.html')


if __name__=='__main__':main()
