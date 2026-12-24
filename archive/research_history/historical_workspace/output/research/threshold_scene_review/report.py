"""Easy Burmese scene-by-scene report of the original five-threshold study."""
import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
NOTES={
'MOT17-02-FRCNN':('Threshold မြှင့်ခြင်းက FP လျော့ပေမယ့် FN နှင့် IDSW တိုးပြီး IDF1/HOTA ကျပါတယ်။ Baseline .10 က စမ်းထားသမျှထဲမှာ အကောင်းဆုံးပါ။ Weak outputs ထဲမှာ FP ပိုများသော်လည်း အဲဒီ ratio တစ်ခုတည်းနဲ့ threshold မြှင့်ရင်ကောင်းမယ်လို့ မဆုံးဖြတ်နိုင်ပါ။','မူလ cache မှာ useful box မရှိမှုကို ဦးစားပေးစစ်ပါ။ Box ရှိတဲ့ FN တွေမှာ ယခင် GT match မရှိသေးခြင်းနှင့် track expire ဖြစ်ခြင်းကို ခွဲကြည့်ပါ။'),
'MOT17-04-FRCNN':('ဒီ scene မှာ .12 က IDF1/HOTA အကောင်းဆုံးဖြစ်ပါတယ်။ .13 လည်း baseline ထက်ကောင်းပေမယ့် .12 ထက်မကောင်းပါ။ Threshold မြှင့်ပြီး FN တိုးသော်လည်း identity ဆိုင်ရာ aggregate score တိုးနိုင်တာကို ပြပါတယ်။','Weak box မှန်/မှား အရေအတွက်ကိုသာ မကြည့်ဘဲ၊ ပယ်လိုက်တဲ့ box တစ်ခုက နောက် assignment/track history ကို ဘယ်လိုပြောင်းသလဲ စစ်ပါ။'),
'MOT17-05-FRCNN':('ဒီ scene မှာ .10 က အကောင်းဆုံးပါ။ .13 မှာ FP လျော့သော်လည်း FN၊ IDSW၊ Frag တိုးပြီး score ကျပါတယ်။ Box ရှိသော်လည်း လွတ်သောအုပ်စု၏ အကြီးဆုံး label က active confirmed track မရှိခြင်းဖြစ်ပါတယ်။','Track စတင်ခြင်း/confirmation နှင့် သက်ဆိုင်ရာလူ၏ active track ရှိမရှိကို စစ်ပါ။ Active tracks အချို့ရှိခြင်းကို target လူ၏ active track ရှိသည်ဟု မယူဆပါနှင့်။'),
'MOT17-09-FRCNN':('ဒီ scene မှာ .15 က အကောင်းဆုံးဖြစ်သော်လည်း .13 က baseline ထက် အနည်းငယ်ဆိုးပါတယ်။ Threshold ရလဒ်က အစဉ်လိုက်တိုး/ကျမနေပါ။ Box ရှိတဲ့ FN အများစုမှာ supporting box ကို export လုပ်ထားပြီး CLEAR က ဤ GT နှင့် မချိတ်နိုင်ခြင်းပါ။','One-to-one evaluation ambiguity၊ လူချင်းထပ်နေသော boxes၊ duplicate/assignment ဖြစ်ရပ်တွေကို frame ဖြင့်စစ်ပါ။ ဒီ label ကို physical ID မှားခြင်းတစ်ခုတည်းဟု မခေါ်နိုင်ပါ။'),
'MOT17-10-FRCNN':('ဒီ scene မှာ .12 / .125 / .13 သုံးခု၏ output ဖိုင်များ အတိအကျတူပါတယ်။ .13 မှာ အသစ်ပြန်ရသော GT observation မရှိဘဲ ယခင် TP 14 ခု လွတ်သွားပါတယ်။ ဒါပေမယ့် global IDTP က 3,574 မှ 3,660 သို့တိုးပြီး IDF1 ပိုကောင်းလာပါတယ်။ IDSW နှင့် Frag အရေအတွက်က မပြောင်းပါ။','ဒီရလဒ်က ပိုများသောလူကို detect လုပ်နိုင်ခြင်း မဟုတ်ပါ။ Global identity assignment ကွာခြားမှုကို စစ်ရမယ့် scene ပါ။ .12–.13 ကြား decimal ထပ်စမ်းခြင်းထက် trajectory နှင့် first divergence ကိုစစ်တာ ပိုအဓိပ္ပာယ်ရှိပါတယ်။'),
'MOT17-11-FRCNN':('ဒီ scene မှာ .13 က အကောင်းဆုံးပါ။ Weak .10–.15 outputs တွင် TP 8 ခုနှင့် FP 21 ခုရှိပါတယ်။ .13 သို့မြှင့်ရာတွင် FP လျော့ပြီး IDF1/HOTA တက်ပေမယ့် FN နှင့် Frag အနည်းငယ်တိုးပါတယ်။ FN 82.2% က original cache မှာ usable box မရှိတဲ့အုပ်စု ဖြစ်ပါတယ်။','Threshold filtering က အကျိုးရှိသော်လည်း FN အကြီးဆုံးအုပ်စုကို မဖြေရှင်းနိုင်ပါ။ Original detection coverage/localization ကို သီးခြားစစ်ရန် ဦးစားပေးပါ။'),
'MOT17-13-FRCNN':('ဒီ scene မှာ .10 က အကောင်းဆုံးပါ။ Baseline weak outputs 24 ခုထဲတွင် TP 20 ခုပါသောကြောင့် အသုံးဝင်သော weak observations များရှိပါတယ်။ .13 မှာ FP 2 ခုသာလျော့ပြီး FN 56 ခုတိုးပါတယ်။ Frag လျော့သော်လည်း IDF1/HOTA ကျပါတယ်။','Useful weak observations ဆုံးရှုံးမှုနှင့် နောက် frames ၏ continuity ပြောင်းလဲမှုကို စစ်ပါ။ Frag နည်းခြင်းတစ်ခုတည်းဖြင့် tracking ကောင်းလာသည်ဟု မကောက်ချက်ချပါနှင့်။'),
'MOT20-01':('Threshold .10 က IDF1/HOTA အကောင်းဆုံးပါ။ .13 မှာ FP လျော့သော်လည်း FN နှင့် IDSW တိုးပါတယ်။ Frag လျော့ခြင်းက အခြား metric များတိုးတက်ကြောင်း မဆိုလိုပါ။','Low-score observations ပယ်ပြီး လူကို လွတ်သွားမှုနှင့် tracking history ပြောင်းလဲမှုကို စစ်ပါ။ Detection support မရှိမှုလည်း FN အများစု ဖြစ်ပါတယ်။'),
'MOT20-02':('ဒီ scene မှာ .13 ဖြင့် FP၊ IDSW၊ Frag လျော့သော်လည်း FN တိုးပြီး IDF1/HOTA ကျပါတယ်။ Error count အချို့လျော့ခြင်းနှင့် identity/coverage quality တိုးတက်ခြင်းကို ခွဲကြည့်ရန် လိုပါတယ်။','Coverage ဆုံးရှုံးမှုကို အရင်စစ်ပါ။ Track အချို့လွတ်သွားလို့ switch/fragment ဖြစ်ခွင့်နည်းလာခြင်း ပါမပါကို trajectory ဖြင့် ထပ်စစ်ရမည်။ လက်ရှိ metric တစ်ခုတည်းနှင့် အကြောင်းရင်းမသတ်မှတ်ပါ။'),
'MOT20-03':('ဒီ scene မှာ .10 က အကောင်းဆုံးပါ။ Baseline weak outputs များ၏ evaluated precision 82.4% ဖြစ်ပြီး၊ .13 က FN 4,531 ခု တိုးစေပါတယ်။ .13 HOTA ကျဆင်းမှုက scene အားလုံးထဲတွင် အကြီးဆုံးပါ။','Useful weak boxes ပယ်ခံရခြင်း၊ ယခင် track မချိတ်ဖူးခြင်းနှင့် expired/lost histories ကို ဦးစားပေးစစ်ပါ။ Higher threshold ကို blanket rule အဖြစ် သုံးခြင်းက ဒီ scene မှာ ထိခိုက်ပါတယ်။'),
'MOT20-05':('ဒီ scene မှာ baseline tracking recall က 8.49% သာရှိပြီး အခြေခံ coverage အားနည်းပါတယ်။ Baseline weak outputs များ၏ evaluated precision 88.0% ဖြစ်ပါတယ်။ .13 က FP 217 ခုလျှော့ပေမယ့် FN 4,204 ခုတိုးပြီး IDF1/HOTA ကျပါတယ်။','Detection support မလုံလောက်မှုနှင့် သက်ဆိုင်ရာလူအတွက် မတည်မြဲသော track histories နှစ်ခုလုံးကို စစ်ရမည်။ Threshold decimal သေးသေးလေးပြောင်းခြင်းတစ်ခုတည်းဖြင့် ဒီအခြေခံပြဿနာကို မဖြေရှင်းနိုင်ပါ။'),
}
REASON_LABELS={
'support_exported_but_clear_unmatched':'Box export ရှိသော်လည်း CLEAR က ဤ GT နှင့် မချိတ်နိုင်',
'support_exported_but_removed_in_preprocessing':'Supporting outputs ကို evaluation preprocessing က ဖယ်ရှား',
'unused_high_box_birth_confirmation_wait':'Unused high box: track အသစ် confirmation စောင့်နေ',
'unused_low_has_active_edge_assignment_competition':'Low box အတွက် eligible active edge ရှိသော်လည်း အခြား assignment ကိုရွေး',
'unused_low_prior_gt_track_lost_iou_eligible':'ယခင် GT track lost ဖြစ်ပြီး low stage မပါဝင်နိုင်',
'unused_low_overlaps_unconfirmed_track':'Low box က tentative track နှင့် overlap ရှိ',
'unused_low_active_pool_but_no_iou_edge':'Active pool ရှိပေမယ့် supporting low box နှင့် IoU edge မရှိ',
'unused_low_no_active_confirmed_track':'Supporting low box ရှိပေမယ့် active confirmed track မရှိ',
}

def read(name):return list(csv.DictReader((OUT/name).open()))
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def img(path):return '<img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'" alt="Scene comparison">'

def main():
    details=json.loads((OUT/'scene_details.json').read_text())
    figures={r['sequence']:r for r in json.loads((OUT/'illustrative_frames.json').read_text())}
    transitions=read('scene_GT_transitions.csv');partitions=read('scene_FN_partition.csv')
    sections=[];overview=[];text=['ပထမ Threshold Experiment — Scene တစ်ခုချင်းစီ ခွဲခြမ်းသုံးသပ်ချက်',
        'Threshold 0.10 / 0.12 / 0.125 / 0.13 / 0.15 သာ ပါဝင်သည်။ Recovery experiment မပါပါ။ Tracker/YOLO မပြန် run ဘဲ မူလ outputs ကို ပြန်စစ်သည်။',
        'ဒီ report ၏ detector input reference သည် မူလ score >=.10 cache ဖြစ်သည်။ နောက် .08 experiment ကို threshold နည်းလမ်းတစ်ခုအဖြစ် မထည့်ထားပါ။',
        'FN ကို A: original .10 cache မှာ IoU .5 ပြည့် box မရှိ၊ B: original box ရှိသော်လည်း raised floor အောက်၊ C: score ပြည့် box ရှိသော်လည်း CLEAR GT observation မချိတ်နိုင် ဟုခွဲသည်။',
        'A+B+C = actual FN ဖြစ်သည်။ FN observations သည် လူတစ်ယောက်/frame တစ်ခုကို ရေတွက်ခြင်းဖြစ်ပြီး unique လူအရေအတွက် မဟုတ်ပါ။',
        'Scene-best threshold သည် စမ်းထားသော development scene ပေါ်မှ ရွေးချယ်မှုသာ ဖြစ်သည်။ Independent validation မဟုတ်ပါ။','']
    audit={}
    plateau=HERE.parent/'threshold_sweep/results/MOT17/trackers'
    hashes=[hashlib.sha256((plateau/v/'data/MOT17-10-FRCNN.txt').read_bytes()).hexdigest() for v in ('fixed012','fixed0125','fixed013')]
    assert len(set(hashes))==1;audit['MOT17_10_three_plateau_exports_byte_exact']=True
    for scene,obj in details.items():
        s=obj['summary'];group=obj['metrics'];benchmark=s['benchmark']
        explanation,priority=NOTES[scene]
        weak_n=s['selected_010_015_TP']+s['selected_010_015_FP']
        precision='N/A' if s['selected_010_015_precision_pct'] is None else f"{s['selected_010_015_precision_pct']:.1f}%"
        overview.append([scene,s['best_HOTA_floors'],f"{s['common_013_delta_HOTA']:+.3f}",f"{s['A_pct_of_baseline_FN']:.1f}%",f"{s['baseline_tracking_recall_pct']:.1f}%"])
        metricrows=[]
        for r in group:
            metricrows.append([f"{r['threshold']:g}",*[f"{int(r[k]):,}" for k in ('FP','FN','IDSW','Frag')],f"{r['IDF1']:.4f}",f"{r['HOTA']:.4f}",f"{r['low_visibility_recall_pct']:.3f}%"])
        partition=[]
        for r in partitions:
            if r['sequence']==scene:partition.append([f"{float(r['threshold']):g}",f"{int(r['A_no_support_in_original_010_cache']):,}",f"{int(r['B_support_filtered_by_raised_floor']):,}",f"{int(r['C_support_available_but_missed']):,}"])
        tr=next(r for r in transitions if r['sequence']==scene and r['variant']=='fixed013')
        masks=obj['baseline_selected_masks']['fixed013']
        top=obj['top_supported_reasons'][:3]
        text.extend([scene,explanation,'ဦးစားပေးစစ်ရန်: '+priority,
            f"Baseline GT observations {s['GT']:,}; tracking recall {s['baseline_tracking_recall_pct']:.2f}%; optimistic geometric capacity reference {s['baseline_optimistic_capacity_recall_pct']:.2f}% (online score မဟုတ်)။",
            f"Baseline FN {s['baseline_FN']:,}: original cache support မရှိ {s['A_no_support_in_original_010_cache']:,} ({s['A_pct_of_baseline_FN']:.2f}%); support ရှိပြီး လွတ် {s['C_support_available_but_missed']:,} ({s['C_pct_of_baseline_FN']:.2f}%)။",
            'Threshold | FP | FN | IDSW | Frag | IDF1 | HOTA | low-vis recall %',*[' | '.join(r) for r in metricrows],
            f".13 vs .10: FP {s['common_013_delta_FP']:+,}; FN {s['common_013_delta_FN']:+,}; IDSW {s['common_013_delta_IDSW']:+,}; Frag {s['common_013_delta_Frag']:+,}; IDF1 {s['common_013_delta_IDF1']:+.4f}; HOTA {s['common_013_delta_HOTA']:+.4f} points။",
            f".13 ဖြင့် ယခင်လွတ်ပြီး ပြန်ချိတ်နိုင် {int(tr['recovered_GT_observations']):,}; ယခင်ချိတ်ပြီး အသစ်လွတ် {int(tr['newly_missed_GT_observations']):,}; အသားတင် FN {int(tr['net_FN_change']):+,}။",
            f"မူလ .10 outputs ကို မပြောင်းဘဲ score mask တင်ကြည့်လျှင် .13 က TP {masks['TP']} နှင့် FP {masks['FP']} ကို ပယ်မည်။ ဒါသည် full replay ၏ net change မဟုတ်ပါ။",
            f"Baseline score .10–.15 outputs: TP {s['selected_010_015_TP']}, FP {s['selected_010_015_FP']}, evaluated precision {precision}; sample {weak_n} outputs။ Raw detector precision မဟုတ်ပါ။",
            'Support ရှိသော FN အများဆုံး အုပ်စုများ:',*[f'{REASON_LABELS[k]}: {n:,}' for k,n in top],
            f"No-IoU-edge အုပ်စုအတွင်း prior GT match မရှိ {s['no_iou_edge_prior_never_CLEAR_matched']:,}; prior track expired {s['no_iou_edge_prior_expired']:,}; prior track active ဖြစ်ပြီးမချိတ်နိုင် {s['no_iou_edge_prior_active_unmatched']:,}။",''])
        fig=figures[scene]
        actual_change=fig['baseline_matched']!=fig['floor013_matched']
        caption=f"မူရင်း frame {fig['frame']}၊ GT {fig['gt_id']}။ .10 တွင် {'matched' if fig['baseline_matched'] else 'missed'}၊ .13 တွင် {'matched' if fig['floor013_matched'] else 'missed'} ဖြစ်ပါတယ်။ ဤပုံသည် ရွေးထားသော ဥပမာတစ်ခုသာဖြစ်ပြီး scene တစ်ခုလုံး score ပြောင်းရခြင်းကို သက်သေမပြပါ။"
        reason_codes={2:'လက်ရှိ score floor အောက်ရှိသော box များသာ ကျန်ခြင်း',
            3:'Supporting output ရှိသော်လည်း CLEAR တွင် GT နှင့် မချိတ်နိုင်ခြင်း',
            4:'Supporting outputs များ evaluation preprocessing တွင် ဖယ်ရှားခံရခြင်း',
            5:'High box ကို track အသစ်အဖြစ်စတင်ပြီး confirmation စောင့်ခြင်း',
            6:'Eligible active edge ရှိသော်လည်း အခြား assignment ကိုရွေးခြင်း',
            7:'ယခင် GT track က lost ဖြစ်ပြီး low stage မပါဝင်နိုင်ခြင်း',
            8:'Low box က unconfirmed track နှင့် overlap ရှိခြင်း',
            9:'Active pool ရှိသော်လည်း supporting low box နှင့် eligible IoU edge မရှိခြင်း',
            10:'Active confirmed track မရှိခြင်း'}
        missed_code=fig['floor013_reason_code'] if fig['baseline_matched'] else fig['baseline_reason_code']
        caption+=' လွတ်သောဘက်တွင် စစ်တွေ့သော label: '+reason_codes.get(missed_code,'usable cached box မရှိခြင်း')+'။'
        if scene=='MOT17-10-FRCNN':
            caption+=' ဒီ frame မှာ baseline box score 0.187 ဖြစ်လို့ .13 ထက်မြင့်ပါတယ်။ လက်ရှိ box score တစ်ခုတည်းကြောင့် ပယ်ခံရတာ မဟုတ်ဘဲ .13 run ရဲ့ track/matching အခြေအနေ ကွာနေခြင်းပါ။'
        assert actual_change,scene
        sections.append(f'<section id="{scene}"><h2>{scene}</h2><div class="note"><b>တွေ့ရှိချက်:</b> '+explanation+'<br><b>ဦးစားပေးစစ်ရန်:</b> '+priority+'</div>'
            +table(['Floor','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑','Low-vis recall ↑'],metricrows)
            +f'<p><b>0.13 နှင့် 0.10:</b> FP {s["common_013_delta_FP"]:+,}၊ FN {s["common_013_delta_FN"]:+,}၊ IDSW {s["common_013_delta_IDSW"]:+,}၊ Frag {s["common_013_delta_Frag"]:+,}။ HOTA {s["common_013_delta_HOTA"]:+.4f} points ဖြစ်ပါတယ်။</p>'
            +'<h3>FN ဘယ်အဆင့်မှာ လွတ်သလဲ?</h3>'+table(['Floor','A: original .10 box မရှိ','B: raised score floor ကြောင့်ပယ်','C: eligible box ရှိသော်လည်းလွတ်'],partition)
            +f'<p>Baseline FN ထဲမှာ <b>{s["A_pct_of_baseline_FN"]:.1f}%</b> က original cache support မရှိတာပါ။ Tracking recall က {s["baseline_tracking_recall_pct"]:.2f}% ဖြစ်ပါတယ်။ Box ရှိသော်လည်း လွတ်သော အုပ်စုအများဆုံး ၃ ခုက—</p>'
            +table(['စစ်တွေ့သော အခြေအနေ','FN observations'],[[REASON_LABELS[k],f'{n:,}'] for k,n in top])
            +f'<p>No-IoU-edge အုပ်စုထဲတွင် ယခင် GT match မရှိ {s["no_iou_edge_prior_never_CLEAR_matched"]:,}၊ prior track expired {s["no_iou_edge_prior_expired"]:,}၊ prior track active ဖြစ်ပြီး မချိတ်နိုင် {s["no_iou_edge_prior_active_unmatched"]:,} ပါ။ ဤအရေအတွက်များကို Kalman မှားကြောင်း တစ်ခုတည်းဟု မယူဆရပါ။</p>'
            +f'<p><b>Weak outputs (.10–.15):</b> TP {s["selected_010_015_TP"]} / FP {s["selected_010_015_FP"]}၊ selected-output precision {precision} ပါ။ Sample {weak_n} ခုဖြစ်ပြီး raw detector quality ကို တိုက်ရိုက်မတိုင်းတာပါ။</p>'
            +f'<p><b>.13 full replay:</b> ပြန်ချိတ်နိုင် {int(tr["recovered_GT_observations"]):,}၊ အသစ်လွတ် {int(tr["newly_missed_GT_observations"]):,}။ မူလ outputs ပေါ် score mask တင်ရုံဖြင့် ပယ်မည့် TP {masks["TP"]} / FP {masks["FP"]} နှင့် မတူနိုင်ပါ။ Track history နှင့် assignment များပါ ပြောင်းနိုင်ပါတယ်။</p>'
            +img(Path(fig['image']))+'<p class="caption">'+caption+'</p></section>')
    conclusion=[
        'အဓိကကောက်ချက်',
        '1. Threshold တစ်ခုက scene အားလုံးအတွက် မကောင်းပါ။ .13 သည် MOT17 scenes 7 ခုထဲမှ 3 ခုတွင် HOTA ပိုကောင်းပြီး 4 ခုတွင် ပိုဆိုးသည်။ MOT20 scenes 4 ခုလုံးတွင် .13 သည် .10 ထက် ပိုဆိုးသည်။',
        '2. Baseline .10 တွင် scene 11 ခုလုံး၏ FN အများစု (54.7%–82.2%) သည် original .10 cache မှာ IoU .5 ပြည့်သော box မရှိသော observations ဖြစ်သည်။ ဤအုပ်စုကို existing-box matching တစ်ခုတည်းဖြင့် မဖြေရှင်းနိုင်ပါ။',
        '3. Supporting box ရှိသော်လည်း လွတ်သော FN များတွင် never-matched/expired tracks၊ low-stage eligibility၊ assignment/evaluation ambiguity ပါဝင်သည်။ အားလုံးကို Kalman prediction မှားသည်ဟု မသတ်မှတ်ရပါ။',
        '4. Threshold မြှင့်ခြင်းက FP အချို့ကိုလျှော့သော်လည်း useful observations ပယ်နိုင်ပြီး နောက် track history ကိုပါ ပြောင်းနိုင်သည်။ Local weak-output precision နှင့် global score အမြဲတူညီမပြောင်းပါ။',
        '5. ဒီအဆင့်မှာ နည်းအသစ်ထပ်ပေါင်းမည့်အစား representative failure events ကို video/trajectory ဖြင့်စစ်ပြီး detection-support failure နှင့် track eligibility failure ကို ခွဲ၍ hypothesis တစ်ခုချင်းစမ်းသင့်သည်။',
        'ကန့်သတ်ချက်',
        'Original .10 cache မှာ box မရှိခြင်းသည် YOLO က လူကို လုံးဝမမြင်ဟု မဆိုလိုပါ။ Score filtering၊ class filtering၊ NMS နှင့် localization တို့ ပါနိုင်သည်။ Raw network output မရှိဘဲ ထိုအကြောင်းရင်းများကို သီးခြားမခွဲနိုင်ပါ။',
        'Supporting box တစ်ခုသည် GT လူနှစ်ယောက်နှင့် overlap ရှိနိုင်သဖြင့် box ရှိခြင်းသည် correct physical identity ကို သိကြောင်း မဆိုလိုပါ။',
        'Never CLEAR matched ဆိုခြင်းက internal tentative track လုံးဝမရှိကြောင်း မဆိုလိုပါ။ Prior expired track ဆိုခြင်းက current internal tracks အားလုံးပျောက်နေကြောင်း မဆိုလိုပါ။',
        'Combined IDF1/HOTA သည် scene scores ၏ ရိုးရိုး arithmetic average မဟုတ်ပါ။ Combined winner ကို scene တစ်ခုချင်းအတွက် winner ဟု မယူဆရပါ။',
        'Figures များသည် predefined illustrative selection ဖြင့်ရွေးထားခြင်းဖြစ်သည်။ တစ်ပုံတည်းက whole-scene causal explanation မဟုတ်ပါ။ GT ကို offline label/drawing အတွက်သာသုံးသည်။',
        'Audited IDF1 ကိုသုံးသည်။ Legacy IDF1 နှင့် မရောရပါ။ Data ကို ယခင်က ကြည့်ပြီးသားဖြစ်ပြီး statistical significance / independent validation မရှိပါ။']
    text+=conclusion
    (OUT/'report_burmese.txt').write_text('\n'.join(text)+'\n')
    fonts=[]
    for index,weight in ((6,'400'),(1,'700')):
        font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=index);stream=io.BytesIO();font.save(stream)
        fonts.append(f'@font-face{{font-family:Myanmar;src:url(data:font/ttf;base64,{base64.b64encode(stream.getvalue()).decode()});font-weight:{weight};}}')
    links=' · '.join(f'<a href="#{s}">{s}</a>' for s in details)
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ပထမ threshold experiment — scene review</title><style>'+''.join(fonts)+'''
body{font-family:Myanmar,Arial,sans-serif;line-height:2;background:#eef3f5;color:#173743;margin:0}main{max-width:1190px;margin:26px auto;padding:32px;background:white;border-radius:18px}h1,h2,h3{color:#176978}h2{border-top:3px solid #b9d9df;padding-top:24px}.note{padding:20px;background:#e6f4ee;border-left:5px solid #137d89;margin:20px 0}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:11px 8px;border-bottom:1px solid #d5e3e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#205e6b;color:white}tr:nth-child(even){background:#f4f8fa}section{margin:35px 0}img{display:block;max-width:100%;height:auto;margin:20px auto}.caption{font-size:13px;color:#526e78}pre{white-space:pre-wrap;font-family:inherit;font-size:14px}a{color:#167b8b}.nav{font-family:Arial,sans-serif;font-size:14px;line-height:2.2}@media(max-width:650px){main{padding:15px;margin:0}h1{font-size:25px}}
</style><main><h1>ပထမ threshold experiment ကို scene တစ်ခုချင်း ပြန်စစ်ခြင်း</h1><div class="note">ဒီ report မှာ <b>0.10 / 0.12 / 0.125 / 0.13 / 0.15</b> သာ နှိုင်းယှဉ်ထားပါတယ်။ Recovery နည်းလမ်းအသစ် မထည့်ထားပါ။ မူလ ≥0.10 detector cache နှင့် မူလ tracking outputs ကို အခြေခံထားပါတယ်။ Scene-best thresholds က development data ပေါ်က descriptive result တွေပါ။</div><div class="nav">'''+links+'</div><h2>Scene overview</h2>'+table(['Scene','Best HOTA floor(s)','.13 − .10 HOTA','Baseline FN: no original box','Baseline tracking recall'],overview)+img(OUT/'scene_HOTA_changes.png')+img(OUT/'scene_baseline_FN_partition.png')+''.join(sections)+'<h2>နောက်ဆုံးအကဲဖြတ်ချက်နှင့် ကန့်သတ်ချက်များ</h2><pre>'+html.escape('\n'.join(conclusion))+'</pre></main></html>'
    (OUT/'report_burmese.html').write_text(doc)
    checks=json.loads((OUT/'checks.json').read_text());checks.update(audit,eleven_illustrative_changed_GT_observations=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Saved Burmese report: 11 scenes, 55 metric rows, 11 original-frame comparisons.')

if __name__=='__main__':main()
