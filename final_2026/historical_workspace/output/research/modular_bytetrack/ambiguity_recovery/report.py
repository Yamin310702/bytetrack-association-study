"""Portable Burmese research report + static scientific comparison figure."""
import base64, csv, html, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'


def read(name):
    return list(csv.DictReader((OUT/name).open()))


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main():
    combined=read('combined_metrics.csv'); metrics=read('metrics.csv')
    events=read('events.csv'); candidates=read('candidate_margins.csv')
    outcomes=read('recovery_outcomes.csv'); summary=read('recovery_summary.csv')
    scene_order=list(dict.fromkeys(q['sequence'] for q in metrics if q['sequence']!='COMBINED_SEQ'))
    methods=[q['variant'] for q in combined]
    colors=['#65798a','#277da8','#9b5a9a']
    fig, axes=plt.subplots(2,3,figsize=(13,7.6),layout='constrained')
    for ax,key,up in zip(axes.flat,['IDF1','HOTA','FN','FP','IDSW','Frag'],[True,True,False,False,False,False]):
        values=[float(q[key]) for q in combined]
        ax.bar(['E0 baseline','E1 gap-1','E2 margin .10'], values,color=colors,width=.58)
        for i,v in enumerate(values):ax.text(i,v+max(values)*.025,f'{v:.3f}' if key in ['IDF1','HOTA'] else f'{int(v):,}',ha='center',fontsize=10)
        ax.set_ylim(0,max(values)*1.2);ax.set_title(key+(' (higher is better)' if up else ' (lower is better)'),fontsize=11)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('YOLOv8n + own tracker: recovery ablation\n7 development scenes / 2,652 frames / identical cached detections',fontsize=15)
    chart=OUT/'comparison.png';fig.savefig(chart,dpi=160);plt.close(fig)
    # Meaningful archive checks: baseline equality already checked in run.py.
    candidate_keys={(q['sequence'],q['variant'],q['frame'],q['track_id'],q['det_index']):q for q in candidates}
    all_extra=[q for q in events if q['stage']=='recovery']
    assert all(int(q['missed_frames'])==1 for q in all_extra)
    for q in all_extra:
        detail=candidate_keys[(q['sequence'],q['variant'],q['frame'],q['track_id'],q['det_index'])]
        assert detail['allowed']=='True'
        if q['variant']=='E2_margin010':
            assert min(float(detail['row_margin']),float(detail['col_margin']))>=.10
    seen_tracks,seen_dets=set(),set()
    for q in events:
        key=(q['sequence'],q['variant'],q['frame'])
        assert (*key,q['track_id']) not in seen_tracks
        assert (*key,q['det_index']) not in seen_dets
        seen_tracks.add((*key,q['track_id']));seen_dets.add((*key,q['det_index']))
    checks=json.loads((OUT/'checks.json').read_text())
    checks.update(all_selected_recoveries_gap1=True, all_E2_selected_margins_verified=True,
                  unique_track_and_detection_per_frame=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    result_table=table(['Model','IDF1 ↑','HOTA ↑','FN ↓','FP ↓','IDSW ↓','Frag ↓'],[[q['variant'],f"{float(q['IDF1']):.3f}",f"{float(q['HOTA']):.3f}",q['FN'],q['FP'],q['IDSW'],q['Frag']] for q in combined])
    delta=[]
    for scene in scene_order:
        r={q['variant']:q for q in metrics if q['sequence']==scene};b=r['E0_control']
        for m in methods[1:]:
            q=r[m];delta.append([scene,m,f"{float(q['IDF1'])-float(b['IDF1']):+.3f}",f"{float(q['HOTA'])-float(b['HOTA']):+.3f}",*(f"{int(q[k])-int(b[k]):+d}" for k in ['FN','FP','IDSW','Frag'])])
    scene_table=table(['Scene','Model','ΔIDF1','ΔHOTA','ΔFN','ΔFP','ΔIDSW','ΔFrag'],delta)
    recovery_table=table(['Model','Selected','Same previous GT','Changed GT owner','CLEAR FP','Unanchored TP','Ignored'],[[q[k] for k in ['variant','selected','same_previous_GT','cross_GT_owner_change','CLEAR_FP','unanchored_TP','ignored']] for q in summary])
    wrong=[]
    for q in outcomes:
        if q['variant']=='E2_margin010' and q['outcome']=='cross_GT_owner_change':
            detail=candidate_keys[(q['sequence'],q['variant'],q['frame'],q['track_id'],q['det_index'])]
            wrong.append([q['sequence'],q['original_frame'],'T'+q['track_id'],'GT'+q['previous_GT']+' → GT'+q['current_GT'],f"{float(q['IoU']):.3f}",f"{float(detail['row_margin']):.3f}",q['current_IDSW']])
    wrong_table=table(['Scene','Original frame','Track','GT owner change','IoU','Row margin','CLEAR IDSW now'],wrong)
    # Compare E1/E2 selected event sets only where trajectories first differ.
    changed=[]
    for scene in scene_order:
        p1=OUT/'MOT17/trackers/E1_gap1/data'/(scene+'.txt');p2=OUT/'MOT17/trackers/E2_margin010/data'/(scene+'.txt')
        if p1.read_bytes()!=p2.read_bytes():changed.append(scene)
    encoded=base64.b64encode(chart.read_bytes()).decode()
    report=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Recovery experiment — Burmese report</title>
<style>body{{font-family:"Noto Sans Myanmar","Myanmar MN",sans-serif;max-width:1100px;margin:auto;padding:32px 24px;color:#1b2935;background:#fafbfd;font-size:15px;line-height:1.95}}h1,h2{{line-height:1.5;color:#182d43}}h1{{font-size:27px}}h2{{font-size:21px;margin-top:35px}}.muted{{color:#526476}}table{{border-collapse:collapse;width:100%;background:white;font-size:13px;line-height:1.65}}th,td{{border:1px solid #d8e0e8;padding:9px;text-align:left}}th{{background:#edf2f7}}.scroll{{overflow-x:auto}}img{{width:100%;height:auto}}code,pre{{font-family:monospace;background:#edf2f7}}pre{{padding:18px;overflow:auto;line-height:1.6}}li{{margin-bottom:8px}}a{{color:#176a9e}}</style>
<h1>ပျောက်သွားသော track ကို low-score box ဖြင့် ပြန်ချိတ်ခြင်း</h1>
<p class="muted">28 November 2026 · YOLOv8n + own modular tracker · 7 scenes / 2,652 frames · development experiment</p>
<h2>၁။ အဓိကရလဒ်</h2>
<p><strong>Gap-1 recovery က FN လျော့ပြီး IDF1/HOTA အနည်းငယ်တိုးပေမယ့် FP နှင့် fragmentation တိုးပါတယ်။ IoU margin 0.10 ထည့်ခြင်းက gap-1 ရိုးရိုးထက် မကောင်းပါ။</strong> E2 ကို “ပိုလုံခြုံသော tracker” ဟု သက်သေပြထားခြင်း မရှိပါ။</p>
{result_table}
<p>E0 → E1: FN −161၊ FP +83၊ IDSW မပြောင်း၊ Frag +17၊ IDF1 +0.281 points၊ HOTA +0.254 points ဖြစ်ပါတယ်။ E1 → E2: FN +9၊ FP −1၊ IDSW +1၊ Frag −2၊ IDF1 −0.045 points၊ HOTA −0.037 points ဖြစ်ပါတယ်။ ရလဒ်ကွာခြားချက်များသည် statistical significance သက်သေ မဟုတ်ပါ။</p>
<img alt="Six metric comparison charts with zero-based axes" src="data:image/png;base64,{encoded}">
<h2>၂။ ဘာတစ်ခုကိုပဲ ပြောင်းစမ်းသလဲ?</h2>
<ul><li><strong>E0:</strong> လက်ရှိ D tracker။ အရင် frame မှာ observation ရခဲ့သော confirmed track များကိုသာ low-score matching ပေးပါတယ်။</li>
<li><strong>E1:</strong> E0 ၏ high၊ active-low stages ပြီးနောက် ကျန် low boxes ကို တစ် frame လွတ်ထားသော lost tracks နှင့် ထပ်ချိတ်ပါတယ်။</li>
<li><strong>E2:</strong> E1 နှင့်တူပြီး extra recovery တွင် row/column IoU margin နှစ်ခုလုံး 0.10 မီမှ ချိတ်ပါတယ်။</li></ul>
<pre>gap = current_frame - last_seen - 1
extra recovery requires gap == 1
row_margin = pair_IoU - max(other detections' IoU for this track)
column_margin = pair_IoU - max(other lost tracks' IoU for this detection)
E2 requires IoU &gt;= 0.50 AND both margins &gt;= 0.10</pre>
<p>Competitor သည် IoU 0.50 မမီလည်း margin တွက်ရာတွင် ပါပါတယ်။ Competitor မရှိလျှင် 0 ဟုယူပါတယ်။ E2 က မချိတ်သော track ကို ချက်ချင်းမဖျက်ပါ။ Buffer အတွင်း နောက် high box ရလာလျှင် ID အဟောင်းဖြင့် ပြန်ချိတ်နိုင်ပါတယ်။</p>
<p>Detector၊ cached boxes၊ confidence thresholds (high 0.60 / low 0.10)၊ Kalman၊ assignment၊ confirmation၊ birth rule၊ source-FPS buffer နှင့် output geometry တူညီပါတယ်။ Margin 0.10 သည် စမ်းသပ်မှုမတိုင်မီ သတ်မှတ်သော exploratory value ဖြစ်ပြီး scene တစ်ခုချင်းအတွက် tune မလုပ်ထားပါ။</p>
<h2>၃။ Recovery တွေ တကယ်မှန်သလား?</h2>
{recovery_table}
<p>“Same previous GT” ဆိုသည်မှာ ဒီ track နောက်ဆုံးချိတ်ခဲ့သော GT နှင့် ယခု GT တူခြင်းသာဖြစ်ပါတယ်။ Video တစ်လျှောက် identity အမြဲမှန်ကြောင်း မသက်သေပြပါ။ “Changed GT owner” သည် track တစ်ခု GT တစ်ယောက်မှ တခြားတစ်ယောက်သို့ ပြောင်းခြင်းပါ။ CLEAR IDSW က GT ဘက်မှ track ID ပြောင်းမှုကို ရေတွက်သဖြင့် နှစ်ခုက တူညီသော count မဟုတ်ပါ။ Ignored boxes ကို false positive ထဲ မပေါင်းထားပါ။</p>
<p>Extra recovery တစ်ခုက Kalman state၊ နောက် low-stage eligibility နှင့် အနာဂတ် assignment ကို ပြောင်းနိုင်ပါတယ်။ ဒါကြောင့် 37 recovery updates ရှိပေမယ့် FN က 161 အထိ ပြောင်းနိုင်ပါတယ်။ Recovery event တစ်ခု၏ local label တစ်ခုတည်းဖြင့် အနာဂတ်အကျိုးကို မဆုံးဖြတ်နိုင်ပါ။</p>
<h2>၄။ Margin rule မဖမ်းနိုင်သော မှားချိတ်မှု</h2>
{wrong_table}
<p>ဒီ owner-change နှစ်ခုကို E1 နှင့် E2 နှစ်မျိုးလုံးက လက်ခံပါတယ်။ Margin က ကြီးနေသော်လည်း လူမှားနိုင်ပါတယ်။ <strong>“အခြား candidate ထက် IoU ပိုမြင့်ခြင်း” သည် “လူတစ်ယောက်တည်းဖြစ်ခြင်း” မဟုတ်ပါ။</strong> Competitor မရှိသော wrong candidate ကိုလည်း ဒီ rule က မသိနိုင်ပါ။</p>
<p>Scene02 original frame330 တွင် IoU 0.575 နှင့် 0.541 တို့ ကွာခြားချက် 0.034 သာရှိလို့ E2 က ပယ်ပါတယ်။ E1 ရွေးသော observation သည် offline CLEAR evaluation မှာ FP ဖြစ်ပါတယ်။ ဒီနေရာမှာ local false positive တစ်ခုကို ပယ်နိုင်ပါတယ်။</p>
<p>Scene09 original frame346 တွင် IoU 0.542 နှင့် 0.540 တို့ အလွန်နီးသောကြောင့် E2 က ပယ်ပါတယ်။ E1 observation ကို evaluator က ignored အဖြစ်သတ်မှတ်ထားပါတယ်။ နောက်ပိုင်း scene တစ်ခုလုံးအရ E2 သည် E1 ထက် IDF1/HOTA ကျပြီး IDSW တစ်ခုတိုးပါတယ်။ Local abstention ကို overall improvement ဟု မယူဆသင့်ပါ။</p>
<h2>၅။ Scene တစ်ခုချင်း E0 နှင့် ကွာခြားချက်</h2>
{scene_table}
<p>E1/E2 output ဖိုင်များ ကွဲသော scenes: {', '.join(changed)}။ Scene11 တွင် E1/E2 နှစ်ခုလုံးက baseline ထက် IDF1/HOTA အနည်းငယ်ကျပါတယ်။ Scene13 တွင် aggregate identity scores တိုးသော်လည်း IDSW နှစ်ခုတိုးပါတယ်။ Metric တစ်ခုတည်းဖြင့် ပိုကောင်းကြောင်း မဆုံးဖြတ်ပါ။</p>
<h2>၆။ ဘာတွေ စစ်ပြီးပြီလဲ?</h2>
<ul><li>E0 output သည် scenes 7 ခုလုံးတွင် ယခင် YOLOv8n D output နှင့် byte-for-byte တူပါတယ်။ E0 metrics အားလုံးကို ပြန်စစ်ပြီး တူပါတယ်။</li>
<li>Row/column ambiguity၊ tied IoU၊ gate အောက် competitor၊ gap-1 ID retention၊ abstention ပြီး high-score re-link၊ active-track priority ကို behavior tests ဖြင့် စစ်ထားပါတယ်။</li>
<li>Random 100 frames တွင် recovery-off adapter ၏ outputs နှင့် Kalman states/covariances သည် original နှင့် အတိအကျတူပါတယ်။</li>
<li>Core source files မပြောင်းပါ။ Cache hashes နှင့် detections မပြောင်းကြောင်း စစ်ထားပါတယ်။ GT ကို tracker ဆုံးဖြတ်ချက်တွင် မသုံးပါ။</li></ul>
<h2>၇။ Professor ကို ပြောနိုင်သော ကောက်ချက်</h2>
<p>“Low-score recovery ကို lost track အတွက် တစ် frame ထပ်ခွင့်ပေးတဲ့အခါ FN လျော့ပြီး IDF1/HOTA အနည်းငယ်တိုးပါတယ်။ သို့သော် FP နဲ့ fragmentation တိုးပါတယ်။ Candidate IoU margin 0.10 ကို ထပ်ထည့်တော့ wrong-owner recovery နှစ်ခုကို မတားနိုင်ဘဲ ရိုးရိုး recovery ထက် overall score ကျပါတယ်။ ဒါကြောင့် IoU ambiguity တစ်ခုတည်းက identity correctness ကို မသတ်မှတ်နိုင်ကြောင်း တွေ့ရပါတယ်။”</p>
<p>နောက်ဆုံး model ကို E2 ဟု မရွေးသေးပါ။ Professor ၏ module-analysis ရည်ရွယ်ချက်အတွက် E0 ကို stable reference၊ E1 ကို trade-off experiment၊ E2 ကို မအောင်မြင်သေးသော hypothesis အဖြစ် ပြသနိုင်ပါတယ်။ ဆက်လုပ်လျှင် owner-change cases နှစ်ခု၏ before/after frames နှင့် Kalman residual ကို စစ်ပါ။ Scene တစ်ခုတည်းအတွက် threshold ထပ်ထပ်ပြောင်းခြင်းထက် မသုံးရသေးသော data ဖြင့် validation လုပ်ရန် လိုပါတယ်။</p>
<p class="muted">ကန့်သတ်ချက်: scenes အားလုံး ယခင်က ကြည့်ပြီးသား development data ဖြစ်ပါတယ်။ Independent generalization သို့မဟုတ် statistical significance မပြထားပါ။ Matched-output gap logs သည် true annotated occlusion duration မဟုတ်ပါ။ GT ကို offline audit အတွက်သာ သုံးထားပါတယ်။</p>
<p class="muted">Evidence files: combined_metrics.csv · metrics.csv · recovery_summary.csv · recovery_outcomes.csv · candidate_margins.csv · id_switch_events.csv · checks.json · plan.json</p>
</html>'''
    (OUT/'report_my.html').write_text(report)
    manifest={str(p.relative_to(HERE)):__import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.rglob('*')) if p.is_file() and p.suffix in ['.py','.csv','.json','.html','.png','.txt'] and p.name!='artifact_manifest.json'}
    (OUT/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(OUT/'report_my.html')


if __name__=='__main__':main()
