"""Self-contained audit report with an entry for any validation frame/model."""
import base64,csv,html,json,os
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
OUT=HERE/'results/every_frame_audit'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(name):return list(csv.DictReader((OUT/name).open()))


def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'


def main():
    frames=read('frame_audit.csv');summary=read('combined_frame_summary.csv')
    switches=read('all_IDSW_events.csv');owner_changes=read('owner_change_cases.csv')
    cases=read('all_associations.csv');margin=read('margin_audit_every_frame.csv')
    lifecycle={(q['sequence'],q['variant'],q['frame'],q['track_id']):q for q in read('track_lifecycle_by_frame.csv')}
    switch_states=[]
    for q in switches:
        old=lifecycle.get((q['sequence'],q['variant'],q['frame'],q['gt_previous_track_id']))
        switch_states.append(dict(q,old_track_current_status=old['status'] if old else 'not_retained',
            old_track_current_stage=old['stage'] if old else '',
            old_track_missed_before=old['missed_frames_before'] if old else ''))
    with (OUT/'IDSW_previous_track_status.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(switch_states[0]));w.writeheader();w.writerows(switch_states)
    checks=json.loads((OUT/'checks.json').read_text())
    scenes=list(dict.fromkeys(q['sequence'] for q in frames));methods=list(dict.fromkeys(q['variant'] for q in frames))
    stage_order=['high','low','confirmation','recovery','birth']
    ss=Counter((q['variant'],q['stage']) for q in switches)
    oo=Counter((q['variant'],q['stage']) for q in owner_changes)
    summaries=[]
    for method in methods:
        for stage in stage_order:
            summaries.append(dict(variant=method,stage=stage,CLEAR_IDSW=ss[method,stage],owner_changes=oo[method,stage]))
    with (OUT/'IDSW_owner_changes_by_stage.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    fig,axes=plt.subplots(len(scenes),1,figsize=(12,14),layout='constrained')
    for ax,scene in zip(axes,scenes):
        rr=[q for q in frames if q['sequence']==scene and q['variant']=='E2_margin010']
        x=[int(q['original_frame']) for q in rr]
        ax.stackplot(x,[[int(q[k]) for q in rr] for k in ['FN_no_cached_detection_support','FN_with_cached_detection_support']],colors=['#71849a','#dda24a'],labels=['FN: no cached box support','FN: cached box support exists'])
        ix=[i for i,q in enumerate(rr) if int(q['IDSW'])]
        ax.scatter([x[i] for i in ix],[int(rr[i]['FN'])+1 for i in ix],marker='x',color='#b24466',s=24,label='Frame with ID switch')
        ax.set_title(scene,loc='left',fontsize=10);ax.set_ylabel('FN / frame');ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper right',fontsize=8);axes[-1].set_xlabel('Original source frame (every frame plotted)')
    fig.suptitle('E2 margin .10: every validation frame\nDetection support vs remaining FN; GT used offline only',fontsize=15)
    fig.savefig(OUT/'every_frame_timeline.png',dpi=145);plt.close(fig)
    summary_table=table(['Model','Frames','GT observations','FN','FN: no cached support','FN: support exists','FP','IDSW','Frag'],[[q[k] for k in ['variant','frames','GT','FN','FN_no_cached_detection_support','FN_with_cached_detection_support','FP','IDSW','Frag']] for q in summary])
    stage_table=table(['Model','Stage','CLEAR IDSW','Track GT-owner changes'],[[q['variant'],q['stage'],q['CLEAR_IDSW'],q['owner_changes']] for q in summaries])
    old_status_counts=Counter(q['old_track_current_status'] for q in switch_states if q['variant']=='E2_margin010' and q['stage']=='confirmation')
    old_status_table=table(['Previous track current status','E2 IDSW at confirmation'],[[k,v] for k,v in old_status_counts.items()])
    extra=[q for q in owner_changes if q['variant']=='E2_margin010' and q['stage']=='recovery']
    extra_table=table(['Scene / original frame','Track / GT owner','IoU','Row / column margin','Previous owner status','Old owner best detection IoU','Chosen box vs old owner IoU','Prediction vs old owner IoU','Residual pixels / NIS'],[[q['sequence']+' / '+q['original_frame'],'T'+q['track_id']+': GT'+q['previous_GT']+' → GT'+q['current_GT'],f"{float(q['association_IoU']):.3f}",f"{float(q['row_margin']):.3f} / {float(q['column_margin']):.3f}",q['previous_owner_status'],q.get('old_owner_best_detection_IoU',''),q.get('selected_box_old_owner_IoU',''),q.get('prediction_old_owner_IoU',''),f"{float(q['residual_center_pixels']):.2f} / {float(q['innovation_NIS_4D']):.2f}"] for q in extra])
    e2=next(q for q in summary if q['variant']=='E2_margin010')
    n_margin_frames=sum(int(q['eligible_recovery_edges'])>0 for q in margin if q['variant']=='E2_margin010')
    n_rej_frames=sum(int(q['rejected_mask_edges'])>0 for q in margin if q['variant']=='E2_margin010')
    keys=['sequence','variant','frame','original_frame','GT','detections','high_detections','low_detections','GT_with_detection_support','maximum_one_to_one_detection_support','TP','FN','FN_no_cached_detection_support','FN_with_cached_detection_support','FP','IDSW','Frag','raw_outputs','ignored_outputs','selected_high','selected_low','selected_confirmation','selected_recovery','births','recovery_mask_rejected_edges','owner_changes']
    packed=[[int(q[k]) if k not in ['sequence','variant'] else q[k] for k in keys] for q in frames]
    encoded=base64.b64encode((OUT/'every_frame_timeline.png').read_bytes()).decode()
    doc=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Every-frame tracker audit</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1200px;margin:auto;padding:28px;color:#1b2c3c;line-height:1.95;font-size:15px;background:#fafbfd}}h1,h2{{line-height:1.6}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:35px}}table{{border-collapse:collapse;background:white;width:100%;font-size:12px;line-height:1.65}}th,td{{padding:9px;border:1px solid #d7dfe7;text-align:left}}th{{background:#eaf0f6}}.scroll{{overflow-x:auto}}select,input,button{{font:inherit;padding:6px;margin:4px}}img{{max-width:100%;height:auto}}.muted{{color:#586c7f}}code{{background:#eaf0f6;padding:3px}}</style>
<h1>Frame တစ်ခုချင်းစီ စစ်ဆေးချက် — YOLOv8n + own tracker</h1>
<p class="muted">28 November 2026 · E0 / E1 / E2 · 7 MOT17 half-validation windows</p>
<p><strong>သတ်မှတ်ထားသော frames 2,652 ခုလုံးကို မကျော်ဘဲ စစ်ထားပါတယ်။ Models 3 ခုအတွက် model-frame rows 7,956 ခု ရှိပါတယ်။</strong> Original full sequences ၏ frames 5,316 ခုလုံးကို စစ်ခြင်း မဟုတ်ပါ။ ယခင် experiment သုံးခဲ့သော half-validation windows အားလုံးကို စစ်ခြင်း ဖြစ်ပါတယ်။</p>
<p>GT observation rows {checks['GT_observation_rows']:,} ခု၊ association events {checks['association_rows']:,} ခုနှင့် lifecycle rows {checks['lifecycle_rows']:,} ခုကို audit လုပ်ထားပါတယ်။ Instrumentation ထည့်ပြီး replay လုပ်သော outputs သည် scenes × models = 21 ခုလုံးမှာ archived output နှင့် byte-for-byte တူပါတယ်။</p>
<h2>၁။ Frame counts ပေါင်းလဒ်</h2>{summary_table}
<p>Detection support ဆိုသည်မှာ GT နှင့် IoU ≥ 0.50 ရှိသော cached box တစ်ခု ရှိခြင်းပါ။ Support ရှိပြီး FN ဖြစ်နေခြင်းကို matching အမှားတစ်ခုတည်းဟု မသတ်မှတ်ပါ။ Box-sharing၊ threshold၊ lifecycle၊ confirmation နှင့် assignment တို့လည်း ပါနိုင်ပါတယ်။ One-to-one support ကိုလည်း frame တိုင်း သီးခြားတွက်ထားပါတယ်။</p>
<h2>၂။ ID အမှားက ဘယ် stage မှာ ဖြစ်သလဲ?</h2>{stage_table}
<p><strong>Margin rule သည် E2 ၏ extra recovery stage တစ်ခုတည်းမှာသာ သုံးထားပါတယ်။</strong> High-score stage၊ original active-low stage၊ confirmation၊ births မှ အမှားတွေကို ဒီ rule က မစစ်ပါ။ CLEAR IDSW သည် GT တစ်ယောက်၏ track ID ပြောင်းမှု၊ GT-owner change သည် track တစ်ခု၏ GT လူပြောင်းမှု ဖြစ်လို့ count နှစ်ခုက မတူပါ။</p>
<p>Confirmation အချိန် IDSW ဖြစ်ခြင်းသည် confirmation rule မှားကြောင်း သက်သေ မဟုတ်ပါ။ အရင် ID ဖြင့် ပြန်မချိတ်နိုင်ခဲ့ပြီး track အသစ် confirm ဖြစ်လာချိန်တွင် evaluator က ID ပြောင်းမှုကို မှတ်ခြင်းလည်း ဖြစ်နိုင်ပါတယ်။ E2 ၏ confirmation-stage IDSW 49 ခုအတွက် အရင် track ၏ ယခု status က အောက်ပါအတိုင်း ဖြစ်ပါတယ်။</p>{old_status_table}
<p>Lost 26 ခုက ID အဟောင်းကို buffer ထဲမှာ ရှိနေသေးပေမယ့် ဒီ frame မှာ update မရခဲ့တာပါ။ Matched 9 ခုက အရင် track ကို ဒီ frame မှာ အခြား detection နှင့် ချိတ်ထားတာပါ။ Not retained 13 ခုနှင့် expired 1 ခုတွင် ID အဟောင်းကို ယခု matching pool ထဲ မထိန်းထားတော့ပါ။ ဒါတွေက descriptive states ဖြစ်ပြီး physical cause တစ်ခုတည်းကို မသတ်မှတ်ပါ။</p>
<p>E2 မှာ eligible extra-recovery edge ရှိသော frames {n_margin_frames} ခု၊ margin mask က edge တစ်ခုခု ပယ်ခဲ့သော frames {n_rej_frames} ခု ရှိပါတယ်။ Rejected edges အချို့သည် မူလ assignment ကလည်း မရွေးမည့် candidate များဖြစ်နိုင်လို့ rejected edges အရေအတွက်ကို prevented mistakes အဖြစ် မယူပါ။</p>
<h2>၃။ Margin မတားနိုင်သော recovery နှစ်ခုကို ပြန်စစ်ခြင်း</h2>{extra_table}
<p>ဒီ table က မူလ owner ၏ GT သည် current evaluation frame မှာ ရှိသလား၊ detector support ရှိသလား၊ ရွေးခဲ့သော box က old owner နှင့် မည်မျှထပ်သလဲ၊ prediction က မည်မျှထပ်သလဲကို ပြပါတယ်။ “Previous owner not in current evaluation GT” သည် physical occlusion ဖြစ်ကြောင်း သက်သေမဟုတ်ပါ။ Image inspection မရှိဘဲ အပြည့်အဝ ကွယ်နေခြင်း၊ scene ထွက်ခြင်း စသည်တို့ကို မခွဲနိုင်ပါ။ Residual/NIS သည် descriptive diagnostic သာဖြစ်ပြီး gate အသစ် မသုံးထားပါ။</p>
<p><strong>Scene04 frame613:</strong> မူလလူ GT99 ၏ အကောင်းဆုံး cached-box IoU သည် 0.385 သာဖြစ်ပြီး support gate 0.50 မမီပါ။ Kalman prediction က မူလလူနှင့် IoU 0.721 ရှိသော်လည်း ရရှိသော box ကို evaluator က GT80 နှင့် ချိတ်ပါတယ်။ ဒီ frame မှာ မူလလူအတွက် suitable cached detection မရှိတာကို တွေ့ရပါတယ်။</p>
<p><strong>Scene13 frame495:</strong> မူလလူ GT21 အတွက် detection IoU 0.812 ရှိပါတယ်။ သို့သော် prediction နှင့် မူလလူ GT IoU သည် 0.182 သာရှိပြီး center error 80.25 pixels ဖြစ်နေပါတယ်။ ရွေးခဲ့သော box ကို evaluator က GT22 နှင့် ချိတ်ပါတယ်။ ဒီနေရာမှာ detection support ရှိပေမယ့် prediction/association က identity ကို ဆက်မထိန်းနိုင်တာကို တွေ့ရပါတယ်။ Prediction အဲဒီနေရာသို့ ဘယ်အရင် update က ရောက်စေသလဲကိုတော့ temporal trace ဖြင့် ထပ်စစ်ရပါမယ်။</p>
<h2>၄။ Frame မည်သည့်တစ်ခုမဆို ရွေးကြည့်ပါ</h2>
<p>Scene နှင့် model ကိုရွေးပြီး validation frame ကို ထည့်ပါ။ Original frame နံပါတ်ကို table မှာ တွဲပြပါတယ်။</p>
<label>Scene <select id="scene"></select></label><label>Model <select id="model"></select></label>
<label>Validation frame <input id="frame" type="number" min="1" value="1" style="width:90px"></label>
<button id="prev">Previous</button><button id="next">Next</button><span id="range"></span><div id="detail"></div>
<h2>၅။ Every-frame timeline</h2><p>Original source frame တိုင်းကို ဆက်တိုက် plot လုပ်ထားပါတယ်။ အပြာရောင်က FN ဖြစ်ပြီး detector support မရှိသော GT၊ လိမ္မော်ရောင်က support ရှိပြီး FN ဖြစ်သော GT ဖြစ်ပါတယ်။ ကြက်ခြေခတ်က IDSW ရှိသော frame ဖြစ်ပါတယ်။</p>
<img alt="Every E2 validation frame across seven scenes" src="data:image/png;base64,{encoded}">
<h2>၆။ စစ်ဆေးထားသော အချက်များနှင့် ကန့်သတ်ချက်</h2>
<ul><li>Frame တိုင်း၏ FP၊ FN၊ IDSW၊ fragmentation counts ပေါင်းလဒ်သည် archived evaluator totals နှင့် ပြန်တူပါတယ်။</li>
<li>Association တိုင်းအတွက် stage၊ detector confidence၊ IoU၊ previous/current GT owner၊ output status ကို သိမ်းထားပါတယ်။ Non-birth matches အတွက် prediction၊ residual နှင့် NIS ကိုလည်း သိမ်းထားပါတယ်။</li>
<li>Track တိုင်းအတွက် create၊ matched၊ lost၊ tentative removed၊ expired ကို frame အလိုက် မှတ်ထားပါတယ်။</li>
<li>GT သည် offline audit အတွက်သာ ဖြစ်ပါတယ်။ Tracker ကို detections သာ ပေးပါတယ်။ Core source files နှင့် detection caches မပြောင်းပါ။</li>
<li>ဒီ audit သည် အမှားများကို တိုင်းတာ/ဖော်ပြခြင်း ဖြစ်ပါတယ်။ New rule တစ်ခု၏ improvement၊ physical occlusion cause သို့မဟုတ် independent generalization ကို အတည်ပြုခြင်း မဟုတ်ပါ။</li></ul>
<p class="muted">Files: frame_audit.csv · GT_observation_audit.csv · all_associations.csv · track_lifecycle_by_frame.csv · all_IDSW_events.csv · all_fragmentation_events.csv · margin_audit_every_frame.csv · owner_change_cases.csv · checks.json</p>
<script>const keys={json.dumps(keys)}, data={json.dumps(packed,separators=(',',':'))}, scenes={json.dumps(scenes)}, methods={json.dumps(methods)};
const S=document.getElementById('scene'),M=document.getElementById('model'),F=document.getElementById('frame');
for(const s of scenes)S.add(new Option(s,s));for(const m of methods)M.add(new Option(m,m));
function render(){{const rows=data.filter(r=>r[0]===S.value&&r[1]===M.value);F.max=rows.length;let n=Math.max(1,Math.min(rows.length,Math.floor(Number(F.value)||1)));F.value=n;
document.getElementById('range').textContent='1 – '+rows.length;const r=rows[n-1];document.getElementById('detail').innerHTML='<table><tr><th>Field</th><th>Value</th></tr>'+keys.map((k,i)=>'<tr><td>'+k+'</td><td>'+r[i]+'</td></tr>').join('')+'</table>';}}
S.onchange=M.onchange=()=>{{F.value=1;render();}};F.onchange=render;document.getElementById('prev').onclick=()=>{{F.value=Number(F.value)-1;render();}};document.getElementById('next').onclick=()=>{{F.value=Number(F.value)+1;render();}};render();</script></html>'''
    (OUT/'report_every_frame_my.html').write_text(doc)
    print('E2 extra-recovery frames:',n_margin_frames,'rejection frames:',n_rej_frames)
    print('IDSW by stage:',[q for q in summaries if q['variant']=='E2_margin010'])
    print('Wrong recovery diagnostics:',extra)
    print(OUT/'report_every_frame_my.html')


if __name__=='__main__':main()
