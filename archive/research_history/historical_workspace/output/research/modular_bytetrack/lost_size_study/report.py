"""Portable Burmese ablation report, metrics and actual-frame continuity examples."""
import base64,csv,html,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PROJECT=HERE.parent
os.environ.setdefault('MPLCONFIGDIR',str(PROJECT/'ambiguity_recovery/results/every_frame_audit/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np


def read(p):return list(csv.DictReader(p.open()))
def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
def embed(path):return 'data:image/'+('jpeg' if path.suffix=='.jpg' else 'png')+';base64,'+base64.b64encode(path.read_bytes()).decode()
def box(ax,b,color,label):
    x,y,r,bot=b;ax.add_patch(Rectangle((x,y),r-x,bot-y,fill=False,color=color,lw=2))
    ax.text(x,y-3,label,fontsize=8,color=color,bbox=dict(facecolor='black',alpha=.65,pad=1,edgecolor='none'))


def example(case_id,subgroup):
    selected=[q for q in subgroup if q['case_id']==case_id]
    scene=selected[0]['sequence'];gid=int(selected[0]['gt_id'])
    gt=np.loadtxt(PROJECT.parent/'detector_pipeline_swap/results/common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    checks=[]
    for i,q in enumerate(selected):
        method=q['variant'];tracks=np.loadtxt(OUT/'MOT17/trackers'/method/'data'/(scene+'.txt'),delimiter=',',ndmin=2)
        for j,phase in enumerate(['anchor','return']):
            frame=int(q[phase+'_frame']);original=int(q[phase+'_original_frame']);tid=int(q[phase+'_track_id'])
            im=Image.open(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{original:06d}.jpg').convert('RGB')
            raw=np.asarray(im)
            g=gt[(gt[:,0]==frame)&(gt[:,1]==gid)][0,2:6].copy();g[2:]+=g[:2]
            t=tracks[(tracks[:,0]==frame)&(tracks[:,1]==tid)][0,2:6].copy();t[2:]+=t[:2]
            ax=axes[i,j];ax.imshow(raw)
            left=max(0,min(g[0],t[0])-35);right=min(raw.shape[1],max(g[2],t[2])+35)
            top=max(0,min(g[1],t[1])-35);bottom=min(raw.shape[0],max(g[3],t[3])+35)
            ax.set_xlim(left,right);ax.set_ylim(bottom,top);ax.axis('off')
            box(ax,g,'#00e59a',f'GT{gid}');box(ax,t,'#69c6ff',f'T{tid}')
            ax.set_title(f'{method} | {phase}: original frame {original}\nGT{gid} -> T{tid}',fontsize=10)
            checks.append(dict(method=method,phase=phase,frame=frame,original_frame=original,GT=gid,track_id=tid))
    fig.suptitle(f'{case_id} / {scene}: fixed GT anchor and return\nTrack numbers are compared within each model only',fontsize=13)
    path=OUT/'figures'/(case_id+'.jpg');path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=125,pil_kwargs={'quality':88});plt.close(fig)
    return path,checks


def main():
    metrics=read(OUT/'metrics.csv');combined=read(OUT/'combined_metrics.csv')
    subgroup=read(OUT/'selected26_fixed_anchor_outcomes.csv');checks=json.loads((OUT/'checks.json').read_text())
    assert all(checks['all7_E1_exports_byte_exact'].values())
    methods=[q['variant'] for q in combined];b,f=combined
    keys=['IDF1','HOTA','FN','FP','IDSW','Frag'];delta={k:float(f[k])-float(b[k]) for k in keys}
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,key in zip(axes.flat,keys):
        vals=[float(q[key]) for q in combined];ax.bar(['E1 gap-1','F1 lost size hold'],vals,color=['#698095','#168c7b'],width=.55)
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.025,f'{v:.3f}' if key in ['IDF1','HOTA'] else f'{int(v):,}',ha='center',fontsize=10)
        ax.set_ylim(0,max(vals)*1.2);ax.set_title(key+(' (higher is better)' if key in ['IDF1','HOTA'] else ' (lower is better)'))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Association-only lost-size holding\nSame YOLOv8n caches / all 2,652 development frames',fontsize=15)
    fig.savefig(OUT/'comparison.png',dpi=155);plt.close(fig)
    result_table=table(['Model','IDF1 ↑','HOTA ↑','FN ↓','FP ↓','IDSW ↓','Frag ↓'],[[q['variant'],f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",q['FN'],q['FP'],q['IDSW'],q['Frag']] for q in combined])
    scenes=list(dict.fromkeys(q['sequence'] for q in metrics if q['sequence']!='COMBINED_SEQ'));scene_rows=[]
    for scene in scenes:
        x,y=[q for q in metrics if q['sequence']==scene]
        scene_rows.append([scene,*[f"{float(y[k])-float(x[k]):+.3f}" if k in ['IDF1','HOTA'] else f"{int(y[k])-int(x[k]):+d}" for k in keys]])
    scene_table=table(['Scene','ΔIDF1','ΔHOTA','ΔFN','ΔFP','ΔIDSW','ΔFrag'],scene_rows)
    comparisons=[];improved=[];regressed=[]
    for case in dict.fromkeys(q['case_id'] for q in subgroup):
        x,y=[q for q in subgroup if q['case_id']==case]
        if x['outcome']!='same_ID' and y['outcome']=='same_ID':improved.append(case)
        if x['outcome']=='same_ID' and y['outcome']!='same_ID':regressed.append(case)
        comparisons.append([case,x['sequence'],x['gt_id'],x['anchor_original_frame'],x['return_original_frame'],
            'T'+x['anchor_track_id']+' → T'+x['return_track_id'],x['outcome'],
            'T'+y['anchor_track_id']+' → T'+y['return_track_id'],y['outcome']])
    subgroup_table=table(['Case','Scene','GT','Anchor original','Return original','E1 ID','E1 result','F1 ID','F1 result'],comparisons)
    stages=read(OUT/'IDSW_by_stage.csv')
    stage_table=table(['Stage','E1 IDSW','F1 IDSW'],[[s,*[next(q['IDSW'] for q in stages if q['variant']==m and q['stage']==s) for m in methods]] for s in ['high','low','confirmation','recovery']])
    illustrations=[];image_checks=[]
    for case in ['L05','L18','L20']:
        path,imcheck=example(case,subgroup);image_checks.extend(imcheck)
        rows=[q for q in subgroup if q['case_id']==case]
        caption=f"{case}: E1 {rows[0]['outcome']} → F1 {rows[1]['outcome']}"
        illustrations.append(f'<h3>{html.escape(caption)}</h3><img alt="{html.escape(caption)}" src="{embed(path)}">')
    refs=read(PROJECT/'ambiguity_recovery/results/combined_metrics.csv')
    reference_table=table(['Archived reference','IDF1','HOTA','FP','FN','IDSW','Frag'],[[q['variant'],f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",q['FP'],q['FN'],q['IDSW'],q['Frag']] for q in refs if q['variant'] in ['E0_control','E2_margin010']])
    n_b=sum(q['outcome']=='same_ID' for q in subgroup if q['variant']==methods[0])
    n_f=sum(q['outcome']=='same_ID' for q in subgroup if q['variant']==methods[1])
    report=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lost-size holding experiment — Burmese</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1150px;margin:auto;padding:30px;color:#1b2e40;background:#fafbfd;line-height:1.95;font-size:15px}}h1,h2,h3{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:34px}}h3{{font-size:17px}}table{{border-collapse:collapse;width:100%;font-size:12px;line-height:1.65;background:white}}th,td{{border:1px solid #d8e0e8;padding:9px;text-align:left}}th{{background:#eaf1f6}}img{{width:100%;height:auto}}.scroll{{overflow-x:auto}}pre{{background:#eaf1f6;padding:18px;line-height:1.6;overflow:auto}}.muted{{color:#536a7f}}li{{margin-bottom:8px}}</style>
<h1>Lost track ၏ matching size ကို ထိန်းထားသော စမ်းသပ်မှု</h1>
<p class="muted">28 November 2026 · pretrained YOLOv8n + own modular tracker · E1 vs F1 · scenes 7 ခု / frames 2,652 ခုလုံး</p>
<h2>၁။ အဓိကရလဒ်</h2>
<p><strong>ဒီ development data ပေါ်မှာ IDF1/HOTA တိုးပြီး IDSW 5 ခု၊ FN 16 ခု လျော့ပါတယ်။ သို့သော် FP 8 ခုနှင့် fragmentation 3 ခု တိုးပါတယ်။</strong> Scene တိုင်းမှာ အားလုံးပိုကောင်းခြင်း မဟုတ်ပါ။</p>
{result_table}
<p>E1 → F1: IDF1 {delta['IDF1']:+.3f} points၊ HOTA {delta['HOTA']:+.3f} points၊ IDSW {int(delta['IDSW']):+d} ဖြစ်ပါတယ်။ ဒါက actual end-to-end tracker replay ရလဒ်ဖြစ်ပြီး ယခင် offline edge check သာ မဟုတ်တော့ပါ။ Detector inference ကို cache မှ ပြန်သုံးထားသောကြောင့် inference-speed improvement မဆိုပါ။</p>
<img alt="Six metric comparison, zero-based axes" src="{embed(OUT/'comparison.png')}">
<h2>၂။ ဘာတစ်ခုကို ပြောင်းသလဲ?</h2>
<p>E1 baseline မှာ matching box သည် Kalman predicted center နှင့် predicted width/height ဖြစ်ပါတယ်။ F1 မှာ <strong>frame စချိန် confirmed + lost ဖြစ်နေသော retained track အတွက်သာ</strong> matching center ကို predicted center၊ width/height ကို နောက်ဆုံး raw observed box မှ ယူပါတယ်။</p>
<pre>center_match = center_Kalman_prediction
width_match  = width_last_observation
height_match = height_last_observation

left   = center_x - width_match / 2
right  = center_x + width_match / 2
top    = center_y - height_match / 2
bottom = center_y + height_match / 2</pre>
<p>ဒီ box ကို high-score association နှင့် eligible extra gap1 recovery အတွက် သုံးပါတယ်။ Active/tentative tracks တွင် မသုံးပါ။ Kalman state x၊ covariance P၊ Q/R၊ prediction/update equations၊ stage order၊ thresholds၊ buffer နှင့် raw detection output geometry တူတူထားပါတယ်။ Matching ရွေးချယ်မှု ပြောင်းသွားလျှင် နောက်ပိုင်း state/P က သဘာဝအတိုင်း ကွာသွားနိုင်ပါတယ်။ Filter state ကို size ဖြင့် overwrite လုပ်ခြင်း မရှိပါ။</p>
<p>Margin သည် E1 နှင့် F1 နှစ်ခုလုံးမှာ OFF ဖြစ်ပါတယ်။ ယခင် E2 သည် ဖြစ်ရပ် 26 ခု ရွေးရန် diagnostic source ဖြစ်ပြီး ယခု experiment ၏ baseline က E1 ဖြစ်ပါတယ်။</p>
<h2>၃။ ရွေးထားသော ဖြစ်ရပ် 26 ခုမှာ ဘာပြောင်းသလဲ?</h2>
<p>မူလ E2 မှ ရွေးထားသော GT၊ anchor frame နှင့် return frame တူတူကို models နှစ်ခုတွင် စစ်ပါတယ်။ <strong>တူညီသော ID ဖြင့် anchor မှ return အထိ ချိတ်နိုင်သော ဖြစ်ရပ် E1 {n_b}/26 → F1 {n_f}/26 ဖြစ်ပါတယ်။</strong> ပိုကောင်းလာသော cases: {', '.join(improved)}။ ရှိပြီးသား same-ID result ပျက်သွားသော subgroup cases: {', '.join(regressed) if regressed else 'မရှိ'}။</p>
<p>Track ID နံပါတ်ကို E1 နှင့် F1 ကြား တိုက်ရိုက်မနှိုင်းပါ။ Model တစ်ခုချင်းအတွင်း GT တူ၏ fixed anchor/return IDs တူမတူ စစ်ပါတယ်။ ဒါက retrospective selected subgroup ဖြစ်ပြီး unbiased occlusion-recovery recall မဟုတ်ပါ။ Same anchor/return ID သည် အလယ် frames အားလုံးကို မှန်မှန် track လုပ်နိုင်ကြောင်း အာမမခံပါ။</p>
{subgroup_table}
<h2>၄။ Actual source frames ဖြင့် အောင်မြင်/မအောင်မြင်သော ဥပမာများ</h2>
<p>အစိမ်း = GT box၊ အပြာ = actual tracker output detector box ဖြစ်ပါတယ်။ ပုံထဲက anchor/return frame ကို fixed ထားပြီး row တစ်ခုချင်းအတွင်း ID ဆက်မဆက် ကြည့်ပါ။ L05/L18 တွင် same-ID ပြန်ရပြီး L20 ကိုတော့ မပြင်နိုင်သေးပါ။</p>
{''.join(illustrations)}
<h2>၅။ Scene တစ်ခုချင်း E1 နှင့် ကွာခြားချက်</h2>{scene_table}
<p>Scene02၊ Scene09၊ Scene11 တွင် IDF1/HOTA တိုးပါတယ်။ Scene04 နှင့် Scene13 တွင် scores မပြောင်းပါ။ Scene05 နှင့် Scene10 တွင် IDF1/HOTA အနည်းငယ်ကျပါတယ်။ Scene10 တွင် IDSW တစ်ခု တိုးပါတယ်။ Combined improvement ကို scene တိုင်း၏ improvement ဟု မပြောပါ။</p>
<h2>၆။ IDSW stage breakdown</h2>{stage_table}
<p>Confirmation-stage IDSW 48 → 43 ဖြစ်ပေမယ့် high-stage IDSW 24 → 26 တိုးပါတယ်။ ဒီ counts များသည် switch တွေ့သော stage ကို ဖော်ပြခြင်းဖြစ်ပြီး stage တစ်ခုတည်းက physical cause ဟု မဆိုလိုပါ။ ရွေးထားသော cases 6 ခု same-ID ပြန်ရပေမယ့် overall IDSW က 5 ခုပဲ လျော့တာက အခြား frames တွေမှာလည်း အကျိုး/ဆိုးကျိုး ရှိလို့ပါ။</p>
<h2>၇။ ယခင် reference rows</h2>{reference_table}
<p>ဒီ rows သည် တူညီသော cache အသုံးပြုခဲ့သော archived E0/E2 results ဖြစ်ပါတယ်။ ယခု fresh paired experiment က E1/F1 နှစ်ခုဖြစ်ပြီး official ByteTrack ထက် ပိုကောင်းကြောင်း သက်သေပြခြင်း မဟုတ်ပါ။</p>
<h2>၈။ Verification နှင့် အဓိပ္ပါယ်</h2>
<ul><li>E1 fresh replay သည် scenes 7 ခုလုံးမှာ archived E1 နှင့် byte-for-byte တူပြီး scene/combined metrics 8 rows လုံး တူပါတယ်။</li>
<li>Frame inventories/audits 5,304 rows ရှိပါတယ်။ Frame မကျော်ပါ။ FP/FN/IDSW frame sums သည် evaluator totals နှင့် တူပါတယ်။</li>
<li>Helper inputs မပြောင်းခြင်း၊ center/last-size geometry၊ lost high/low re-link၊ active-track scope၊ measurement မရသည့်အခါ x/P မပြောင်းခြင်း၊ expiry၊ no low births နှင့် disabled-adapter random 150-frame equality ကို စစ်ထားပါတယ်။</li>
<li>Detector caches၊ မူလ core sources နှင့် evaluator မပြောင်းပါ။ GT ကို offline evaluation အတွက်သာ သုံးပါတယ်။ New neural-network training မရှိပါ။</li></ul>
<h2>၉။ Professor ကို ပြောနိုင်သော အနှစ်ချုပ်</h2>
<p>“Lost ဖြစ်နေချိန်မှာ predicted box size လွဲသွားလို့ ID အဟောင်းရဲ့ IoU gate မမီတဲ့ cases တွေကို တွေ့ခဲ့ပါတယ်။ ဒါကြောင့် predicted center ကို ဆက်သုံးပြီး နောက်ဆုံး observation ရဲ့ size ကို matching အတွက် ထိန်းထားတဲ့ module ကို ကိုယ်တိုင်ရေးစမ်းပါတယ်။ IDF1/HOTA တိုးပြီး IDSW 83 မှ 78 သို့ လျော့ပါတယ်။ သို့သော် FP နဲ့ fragmentation အနည်းငယ်တိုးပြီး scene တချို့မှာ ပိုဆိုးပါတယ်။”</p>
<p><strong>နောက်အဆင့်က ဒီ rule ကို မပြောင်းဘဲ မသုံးရသေးသော data မှာ validation လုပ်ခြင်းပါ။</strong> ယခု scenes အားလုံး ယခင်က ကြည့်ပြီးသား development data ဖြစ်သဖြင့် statistical significance၊ generalization သို့မဟုတ် all-cases solution ဟု မဆိုနိုင်သေးပါ။ Detector support မရှိသော FN များကိုလည်း ဒီ module တစ်ခုတည်းဖြင့် မဖြေရှင်းနိုင်ပါ။</p>
<p class="muted">Files: combined_metrics.csv · metrics.csv · selected26_fixed_anchor_outcomes.csv · frame_audit.csv · geometry_changes.csv · IDSW_by_stage.csv · checks.json · plan.json</p>
</html>'''
    (OUT/'report_my.html').write_text(report)
    (OUT/'report_checks.json').write_text(json.dumps(dict(improved_selected_cases=improved,
        regressed_selected_cases=regressed,selected_sameID_counts={methods[0]:n_b,methods[1]:n_f},
        example_images=image_checks,main_comparison='Fresh E1/F1, one-factor association geometry change',
        images_are_actual_source_frames=True),indent=2))
    print(OUT/'report_my.html')


if __name__=='__main__':main()
