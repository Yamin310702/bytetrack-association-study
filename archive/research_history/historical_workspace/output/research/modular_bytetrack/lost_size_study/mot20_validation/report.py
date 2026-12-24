"""Portable Burmese MOT20 follow-up report; disclose every improvement/regression."""
import base64,csv,html,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';STUDY=HERE.parent
os.environ.setdefault('MPLCONFIGDIR',str(STUDY.parent/'ambiguity_recovery/results/every_frame_audit/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):return list(csv.DictReader(path.open()))
def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
def embed(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()


def main():
    plan=json.loads((OUT/'frozen_plan.json').read_text());checks=json.loads((OUT/'checks.json').read_text())
    tracking=json.loads((OUT/'tracking_checks.json').read_text())
    assert all(tracking['all8931_E1_frames_exact_to_original_tracker'].values())
    combined=read(OUT/'combined_metrics.csv');metrics=read(OUT/'metrics.csv')
    old=read(STUDY/'results/combined_metrics.csv');detector=read(OUT/'detector_inventory.csv')
    base,new=combined;keys=['IDF1','HOTA','FN','FP','IDSW','Frag']
    delta={k:float(new[k])-float(base[k]) for k in keys}
    if delta['IDF1']>0 and delta['HOTA']>0:
        finding='MOT20 မှာလည်း IDF1 နှင့် HOTA နှစ်ခုလုံး တိုးပါတယ်။ သို့သော် အခြား metrics နှင့် scene တစ်ခုချင်းကိုပါ တွဲကြည့်ရပါမယ်။'
    elif delta['IDF1']<0 and delta['HOTA']<0:
        finding='MOT20 မှာ IDF1 နှင့် HOTA နှစ်ခုလုံး ကျပါတယ်။ MOT17 တွင် ကောင်းခဲ့ခြင်းကို dataset အားလုံးအတွက် improvement ဟု မယူဆနိုင်ပါ။'
    else:
        finding='MOT20 ရလဒ်မှာ primary metrics နှစ်ခု အတူတူ တိုးလာခြင်း မတွေ့ပါ။ ဒီ rule သည် dataset အားလုံးတွင် တည်ငြိမ်စွာ ကောင်းလာကြောင်း မပြနိုင်သေးပါ။'
    if abs(delta['IDF1'])<.10 and abs(delta['HOTA'])<.10:
        finding+=' ပြောင်းလဲမှုပမာဏသည် အလွန်သေးငယ်ပါတယ်။ အကြီးအကျယ် improvement ဟု မပြောသင့်ပါ။'
    fig,axes=plt.subplots(2,3,figsize=(12,7.3),layout='constrained')
    for ax,k in zip(axes.flat,keys):
        values=[float(q[k]) for q in combined]
        ax.bar(['E1 gap-1','F1 lost-size hold'],values,color=['#70869a','#208b80'],width=.55)
        for i,v in enumerate(values):ax.text(i,v+max(values)*.025,f'{v:.3f}' if k in ['IDF1','HOTA'] else f'{int(v):,}',ha='center',fontsize=10)
        ax.set_ylim(0,max(values)*1.2);ax.set_title(k+(' (higher is better)' if k in ['IDF1','HOTA'] else ' (lower is better)'))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Frozen E1/F1 on MOT20 train\nAll 4 scenes / 8,931 frames / same YOLOv8n COCO-640 detections',fontsize=14)
    fig.savefig(OUT/'comparison.png',dpi=155);plt.close(fig)
    result_table=table(['Model','IDF1 ↑','HOTA ↑','FN ↓','FP ↓','IDSW ↓','Frag ↓'],[[q['variant'],f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",f"{int(q['FN']):,}",f"{int(q['FP']):,}",q['IDSW'],q['Frag']] for q in combined])
    scenes=[q['sequence'] for q in plan['input_inventory']];scene_rows=[]
    for s in scenes:
        b,f=[q for q in metrics if q['sequence']==s]
        scene_rows.append([s,*[f"{float(f[k])-float(b[k]):+.3f}" if k in ['IDF1','HOTA'] else f"{int(f[k])-int(b[k]):+d}" for k in keys]])
    scene_table=table(['Scene','ΔIDF1','ΔHOTA','ΔFN','ΔFP','ΔIDSW','ΔFrag'],scene_rows)
    cross=[]
    for name,pair in [('MOT17 development',old),('MOT20 follow-up',combined)]:
        b,f=pair;cross.append([name,*[f"{float(f[k])-float(b[k]):+.3f}" if k in ['IDF1','HOTA'] else f"{int(f[k])-int(b[k]):+d}" for k in keys]])
    cross_table=table(['Dataset','ΔIDF1','ΔHOTA','ΔFN','ΔFP','ΔIDSW','ΔFrag'],cross)
    support_table=table(['Model','FN total','FN: no cached box support','FN: cached support exists','Low-visibility matches / GT','Low-visibility recall %'],[[q['variant'],f"{int(q['FN']):,}",f"{int(q['FN_no_detection_support']):,}",f"{int(q['FN_with_detection_support']):,}",q['low_visibility_matched']+' / '+q['low_visibility_gt'],f"{float(q['low_visibility_recall_pct']):.3f}"] for q in combined])
    stages=read(OUT/'IDSW_by_stage.csv')
    stage_table=table(['Stage','E1 IDSW','F1 IDSW'],[[s,*[next(q['IDSW'] for q in stages if q['variant']==m and q['stage']==s) for m in ['E1_gap1','F1_lost_size_hold']]] for s in ['high','low','confirmation','recovery']])
    inventory_table=table(['Sequence','Frames','FPS','Image size','YOLO detections'],[[q['sequence'],q['frames'],q['fps'],str(q['width'])+' × '+str(q['height']),next(x['detections'] for x in detector if x['sequence']==q['sequence'])] for q in plan['input_inventory']])
    report=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MOT20 frozen F1 validation</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1150px;margin:auto;padding:30px;color:#192e42;background:#fafbfd;line-height:1.95;font-size:15px}}h1,h2{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:32px}}table{{border-collapse:collapse;width:100%;background:white;font-size:12px;line-height:1.65}}th,td{{border:1px solid #d7e0e8;padding:9px;text-align:left}}th{{background:#eaf1f6}}.scroll{{overflow-x:auto}}img{{max-width:100%;height:auto}}.muted{{color:#536a7e}}li{{margin-bottom:8px}}</style>
<h1>F1 lost-size rule ကို MOT20 ပေါ်မှာ ပြန်စစ်ခြင်း</h1>
<p class="muted">29 November 2026 · frozen E1/F1 · full MOT20 train scenes 4 ခု / frames 8,931 ခုလုံး</p>
<h2>၁။ အဓိကရလဒ်</h2><p><strong>{finding}</strong></p>{result_table}
<p>E1 → F1: IDF1 {delta['IDF1']:+.3f} points၊ HOTA {delta['HOTA']:+.3f} points၊ FN {int(delta['FN']):+d}၊ FP {int(delta['FP']):+d}၊ IDSW {int(delta['IDSW']):+d}၊ Frag {int(delta['Frag']):+d} ဖြစ်ပါတယ်။ Statistical significance ကို မစစ်ထားပါ။</p>
<img alt="Whole-sequence MOT20 comparison charts" src="{embed(OUT/'comparison.png')}">
<h2>၂။ ဘာကို freeze လုပ်ထားသလဲ?</h2>
<p>MOT17 မှာ စမ်းပြီးသော size_tracker.py နှင့် matching_geometry.py ကို hash ဖြင့် တူကြောင်း စစ်ပြီး မပြောင်းဘဲ သုံးထားပါတယ်။ F1 သည် confirmed lost track အတွက် matching center ကို Kalman prediction မှ၊ width/height ကို နောက်ဆုံး raw observation မှ ယူပါတယ်။ Kalman x/P နှင့် update equations ကို overwrite မလုပ်ပါ။</p>
<p>E1/F1 နှစ်ခုလုံးတွင် high threshold 0.60၊ low threshold 0.10၊ high IoU gate 0.30၊ low gate 0.50၊ gap1 recovery၊ margin OFF၊ buffer=sourceFPS ဖြစ်ပါတယ်။ Dataset ပြောင်းချိန် parameter tune မလုပ်ပါ။ All-four-scene စာရင်းကို new detections မထုတ်မီ freeze လုပ်ထားပါတယ်။</p>
<p>YOLOv8n COCO pretrained weights၊ 640 square input၊ CPU FP32၊ confidence 0.10၊ NMS IoU 0.70၊ person class0 နှင့် max_det 1000 ကို MOT17 နှင့် တူတူထားပါတယ်။ MOT20 အတွက် detections အသစ်ထုတ်ပြီး E1/F1 နှစ်ခုလုံးကို တူညီသော cache ပေးထားပါတယ်။ Model training မရှိပါ။</p>
{inventory_table}
<h2>၃။ Scene တစ်ခုချင်း E1 နှင့် ကွာခြားချက်</h2>{scene_table}
<p>Δ သည် F1 − E1 ဖြစ်ပါတယ်။ IDF1/HOTA တွင် positive ပိုကောင်းပြီး FP/FN/IDSW/Frag တွင် negative ပိုကောင်းပါတယ်။ Combined metrics ကို scene averages ရိုးရိုးယူခြင်းဖြင့် မတွက်ပါ။ Whole-sequence evaluator results ကို metric ၏ combine_sequences ဖြင့် ပေါင်းထားပါတယ်။</p>
<h2>၄။ MOT17 နှင့် MOT20 တွင် rule ၏ အကျိုး</h2>{cross_table}
<p>ဒီ table က dataset တစ်ခုချင်းအတွင်း E1 → F1 ပြောင်းလဲမှုကို ပြပါတယ်။ Dataset ခက်ခဲမှု မတူလို့ MOT17/MOT20 absolute score ကို detector/tracker တစ်ခုတည်း၏ effect အဖြစ် မယူပါ။</p>
<h2>၅။ FN နှင့် detection limitation</h2>{support_table}
<p>“Detection support” သည် cached score ≥ 0.10 box တစ်ခု GT နှင့် IoU ≥ 0.50 ရှိခြင်းပါ။ AP၊ one-to-one coverage သို့မဟုတ် identity guarantee မဟုတ်ပါ။ Support ရှိပြီး FN ဖြစ်ခြင်းသည် matching fault တစ်ခုတည်းဟု မဆိုလိုပါ။ Low visibility သည် GT visibility &lt;0.30 ဖြစ်ပြီး unmatched/never-returning cases ပါသော frame-observation recall ကို ပြပါတယ်။</p>
<h2>၆။ IDSW stage breakdown</h2>{stage_table}
<p>Stage က IDSW တွေ့သော အချိန်ကို ပြတာဖြစ်ပြီး physical cause တစ်ခုတည်းကို မသတ်မှတ်ပါ။ Confirmation အချိန် IDSW ဖြစ်ခြင်းသည် အရင် lost track နှင့် ပြန်မချိတ်နိုင်ခဲ့ခြင်းမှလည်း ဖြစ်နိုင်ပါတယ်။</p>
<h2>၇။ Verification</h2>
<ul><li>All 8,931 source frames ကို မကျော်ဘဲ detection ထုတ်ပြီး models နှစ်ခုအတွက် 17,862 frame-audit rows ရှိပါတယ်။</li>
<li>E1 သည် မူလ recovery tracker နှင့် frame 8,931 ခုလုံး output အတိအကျတူပါတယ်။</li>
<li>Image hashes၊ weights/source hashes၊ cache/output hashes၊ GT hashes နှင့် frozen protocol ကို စစ်ထားပါတယ်။</li>
<li>Frame FP/FN/IDSW totals ကို whole-sequence CLEAR results နှင့် ပြန်တိုက်စစ်ထားပါတယ်။ IDF1/HOTA သည် whole-sequence identity-aware evaluation ဖြစ်ပြီး chunk averages မဟုတ်ပါ။</li>
<li>GT ကို offline evaluation အတွက်သာ သုံးပါတယ်။ Detector သည် pixels၊ tracker သည် detections သာ လက်ခံပါတယ်။</li></ul>
<h2>၈။ ဘယ်လို ကောက်ချက်ချသင့်သလဲ?</h2>
<p>{finding} Rule သည် box-size prediction ၏ limitation ကို စစ်ရန် ရည်ရွယ်သော module ablation ဖြစ်ပါတယ်။ Dataset အားလုံးတွင် အကောင်းဆုံး tracker သို့မဟုတ် official ByteTrack ထက် ပိုကောင်းသော algorithm ဟု မပြောပါ။</p>
<p><strong>ဒီအဆင့်က cross-dataset follow-up ဖြစ်ပါတယ်။</strong> MOT20 ကို အရင် project မှာ အခြား detector/tracker experiments ဖြင့် ကြည့်ဖူးတာကြောင့် လုံးဝမမြင်ဖူးသော pristine holdout ဟု မခေါ်ပါ။ ဒီ F1 rule အတွက် MOT20 results ကြည့်ပြီး parameter ပြန်မရွေးထားပါ။ Detector pretraining နှင့် benchmark data လုံးဝမထပ်ကြောင်းလည်း မဆိုပါ။</p>
<p class="muted">Evidence: frozen_plan.json · detector_provenance.json · detector_inventory.csv · metrics.csv · combined_metrics.csv · frame_audit.csv · IDSW_events.csv · checks.json · tracking_checks.json</p>
</html>'''
    (OUT/'report_my.html').write_text(report)
    (OUT/'report_summary.json').write_text(json.dumps(dict(delta=delta,finding=finding,
        pristine_holdout=False,all4_scenes_disclosed=True,parameters_retuned=False),indent=2))
    print(OUT/'report_my.html')


if __name__=='__main__':main()
