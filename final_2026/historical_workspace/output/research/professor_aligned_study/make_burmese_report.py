"""Burmese illustrated report; HTML is rendered to PDF using browser shaping."""
import base64
import csv
import html
import io
import json
from pathlib import Path

from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
WORKSPACE=HERE.parents[2]
PDF_DIR=WORKSPACE/"output/pdf"


def p(text):return "<p>"+text+"</p>"
def ul(items):return "<ul>"+"".join("<li>"+x+"</li>" for x in items)+"</ul>"
def note(text):return '<div class="note">'+text+'</div>'
def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def main():
    rows=list(csv.DictReader((ROOT/"combined_metrics.csv").open()))
    assert len(rows)==12
    data={(r["benchmark"],r["variant"]):r for r in rows}
    names=("iou010","iou015","iou_adaptive","euclidean010","mahalanobis010","mahalanobis_adaptive")
    letters=dict(zip(names,"ABCDEF"))
    cases=json.loads((ROOT/"illustrative_cases.json").read_text())
    case=cases["MOT17_euclidean_rejects_useful"]
    font=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=6)
    stream=io.BytesIO();font.save(stream)
    font_data=base64.b64encode(stream.getvalue()).decode()
    bold=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=1)
    bold_stream=io.BytesIO();bold.save(bold_stream)
    bold_data=base64.b64encode(bold_stream.getvalue()).decode()
    case_data=base64.b64encode((ROOT/"case_figures/MOT17_euclidean_rejects_useful.png").read_bytes()).decode()
    pages=[]
    def page(title,content):
        number=len(pages)+1
        pages.append(f'<section class="page"><header><span>ByteTrack-style tracker သုတေသန</span><span>မြန်မာအစီရင်ခံစာ</span></header><h1>{title}</h1>{content}<footer>Professor feedback အခြေပြု စမ်းသပ်မှု · ၂၃ နိုဝင်ဘာ ၂၀၂၆ <span>{number} / 8</span></footer></section>')

    page('၁။ သုတေသနရည်ရွယ်ချက်နှင့် အဓိကတွေ့ရှိချက်',
        '<div class="eyebrow">OPEN​CV · YOLOX-S · KALMAN FILTER · IoU MATCHING</div>'+
        p('ဒီအစီရင်ခံစာက Professor ပေးထားသော feedback အပေါ် အခြေခံပြီး၊ ကိုယ်ပိုင် tracker ဘယ်လိုအလုပ်လုပ်သလဲ၊ low-confidence boxes သုံးခြင်းကြောင့် ဘာအကျိုးနှင့် ဘာအမှားများ ဖြစ်လာသလဲကို ရှင်းပြထားပါသည်။')+
        note('<b>အဓိကကောက်ချက်</b><br>Prediction uncertainty ကို ထည့်စဉ်းစားသော Mahalanobis gate က Euclidean gate ထက် မှန်ကန်သော observations များကို ပိုထိန်းပေးနိုင်ပါသည်။ သို့သော် စမ်းထားသော settings များတွင် gate ထည့်ခြင်းက overall tracking ပိုကောင်းလာမည်ဟု အာမမခံနိုင်ပါ။')+
        '<h2>Professor ၏ feedback နှင့် ဆက်စပ်သော မေးခွန်းများ</h2>'+
        ul(['OpenCV၊ YOLO၊ Kalman Filter နှင့် IoU ကို ကိုယ်ပိုင် code တွင် ဘယ်လိုချိတ်ဆက်ထားသလဲ။',
            'Low-confidence boxes က လူလွတ်သွားမှုကို လျှော့ပေးသော်လည်း FP ဘာကြောင့်တိုးနိုင်သလဲ။',
            'IoU matching ပေါ်တွင် motion gate ထပ်ထည့်သော်လည်း ဘာကြောင့် တိုးတက်မှုမရနိုင်သလဲ။',
            'Kalman prediction ၏ uncertainty ကို Mahalanobis distance က ဘယ်လိုအသုံးပြုသလဲ။',
            'Fixed confidence threshold နှင့် track-state adaptive threshold တို့၏ အကျိုးသက်ရောက်မှု ဘယ်လိုကွာသလဲ။'])+
        '<h2>စမ်းသပ်မှုအကျယ်အဝန်း</h2>'+
        table(['အချက်','အသေးစိတ်'],[
            ['အဓိက dataset','MOT17: 7 scenes၊ 5,316 frames'],
            ['ဖြည့်စွက် dataset','MOT20: 4 scenes၊ 8,931 frames'],
            ['စုစုပေါင်း','11 scenes၊ 14,247 frames၊ နည်းလမ်း 6 မျိုး'],
            ['ဒေတာအမျိုးအစား','အရင်က လေ့လာထားပြီးသော development data']])+
        p('ဒီစမ်းသပ်မှုတွင် appearance၊ low-score track အသစ်ဖွင့်ခြင်း၊ extra gap recovery နှင့် measurement-noise scaling တို့ကို မထည့်ထားပါ။ မမြင်ဖူးသေးသော dataset ပေါ်က အတည်ပြုရလဒ်အဖြစ်လည်း မသတ်မှတ်ထားပါ။'))

    page('၂။ ကိုယ်ပိုင် tracker အလုပ်လုပ်ပုံ',
        p('ဒီ project သည် ByteTrack ၏ low-confidence association အယူအဆကို အခြေခံထားသော custom implementation ဖြစ်ပါသည်။ Official ByteTrack code သို့မဟုတ် paper ထဲက ကိန်းဂဏန်းရလဒ်များကို တိတိကျကျ ပြန်ထုတ်ထားခြင်း မဟုတ်ပါ။')+
        '<div class="pipeline">OpenCV ဖြင့် frame ဖတ်ခြင်း → YOLOX-S detection → Kalman prediction → high-score matching → low-score matching → ID ပါသော output</div>'+
        '<h2>Frame တစ်ခုစီတွင် လုပ်ဆောင်သော အဆင့်များ</h2>'+
        ul(['မူရင်း JPEG frame ကို OpenCV ဖြင့် ဖတ်ပြီး အဲဒီ frame ၏ YOLOX-S detection boxes ကို အသုံးပြုသည်။',
            'ထိန်းထားသေးသော tracks များ၏ နောက်တည်နေရာကို Kalman Filter ဖြင့် ခန့်မှန်းသည်။',
            'Score ≥ 0.60 ဖြစ်သော high-score boxes များကို IoU ≥ 0.30 ဖြင့် အရင်ချိတ်သည်။',
            'ကျန်ရှိသော active confirmed tracks များကို low-score boxes နှင့် IoU ≥ 0.50 ဖြင့် ချိတ်သည်။ ဒီအဆင့်မှာ motion-gate experiment ကို ထည့်စမ်းထားသည်။',
            'မချိတ်နိုင်သေးသော high-score box မှ tentative track အသစ် စတင်သည်။ နောက် frame တွင် high-score match ရမှ confirmed ဖြစ်သည်။',
            'Match ရသော detection box များကို track ID နှင့်အတူ output ထုတ်သည်။'])+
        '<h2>Track အခြေအနေများ</h2>'+
        table(['အခြေအနေ','အဓိပ္ပာယ်'],[
            ['Tentative','အသစ်စတင်ထားပြီး အတည်မပြုရသေးသော track'],
            ['Active confirmed','Confirmed ဖြစ်ပြီး အရင် frame မှာ တွေ့ထားသော track'],
            ['Lost / retained','လက်ရှိတွင် မတွေ့သော်လည်း buffer အတွင်း ထိန်းထားသော track']])+
        note('Confirmed track ကို source FPS နှင့်ညီသော 1-second buffer အထိ ထိန်းထားပါသည်။ သို့သော် ဒီ core implementation ၏ low-score stage က အရင် frame မှာ တွေ့ထားသော active track ကိုသာ စဉ်းစားပါသည်။ Lost track က high-score matching ဖြင့် ပြန်ချိတ်နိုင်ပါသည်။')+
        p('Kalman state သည် <span class="latin">[cx, cy, w, h, vx, vy, vw, vh]</span> ဖြစ်သည်။ Position၊ box size နှင့် ၎င်းတို့၏ ပြောင်းလဲနှုန်းများကို ထိန်းထားသည်။ Q နှင့် R ကို box height အလိုက် သတ်မှတ်ထားသည်။')+
        p('Detection နှင့် Kalman prediction နှစ်ခုလုံးကို frame တိုင်းတွင် အသုံးပြုပါသည်။ ဒီ experiment မှာ YOLO frames ကို ကျော်မထားပါ။ နည်းလမ်းအားလုံးအတွက် detection တူစေရန် ရှိပြီးသား cache ကို ပြန်သုံးထားခြင်းဖြစ်သည်။')+
        '<div class="small">Code သည် AI-assisted project implementation ဖြစ်ပြီး OpenCV KalmanFilter၊ SciPy Hungarian assignment နှင့် pretrained YOLOX-S ကို အသုံးပြုထားသည်။ Detector ကို ဒီစမ်းသပ်မှုတွင် ပြန်မလေ့ကျင့်ထားပါ။</div>')

    page('၃။ နှိုင်းယှဉ်ထားသော နည်းလမ်း ၆ မျိုး',
        table(['ကုဒ်','နည်းလမ်း','ပြောင်းလဲထားသည့်အချက်'],[
            ['A','IoU + floor 0.10','မူလနှိုင်းယှဉ် baseline၊ extra motion gate မပါ'],
            ['B','IoU + floor 0.15','Low-score floor ကို 0.15 သတ်မှတ်'],
            ['C','IoU + adaptive floor','Track state အလိုက် 0.10 / 0.15 ပြောင်း'],
            ['D','Euclidean + floor 0.10','Low-score matching တွင် R-normalized Euclidean gate ထည့်'],
            ['E','Mahalanobis + floor 0.10','Low-score matching တွင် P + R အသုံးပြုသော gate ထည့်'],
            ['F','Mahalanobis + adaptive','E ၏ gate နှင့် C ၏ threshold policy ပေါင်းသုံး']])+
        '<h2>Adaptive threshold ၏ စည်းမျဉ်း</h2>'+
        p('နောက်ဆုံး high-score match ရခဲ့သည့်အချိန်မှ 2 frames ထက် မကျော်သေးလျှင် floor = 0.10 သုံးသည်။ 3 frames နှင့်အထက်ဖြစ်လျှင် floor = 0.15 သုံးသည်။ High-score observation မရသည်မှာ ကြာလာလျှင် low-score box ကို ပိုတင်းကျပ်စွာ စစ်သည့် ရိုးရိုး track-state heuristic ဖြစ်သည်။ Learned policy မဟုတ်ပါ။')+
        '<h2>Euclidean gate နှင့် Mahalanobis gate</h2>'+
        '<div class="formula">r = detected center − predicted center<br>dE² = (rx² + ry²) / σR²<br>S = Hposition Ppre Hpositionᵀ + Rposition<br>dM² = rᵀ S⁻¹ r</div>'+
        p('<b>Euclidean control</b> က center displacement ကို measurement-noise scale ဖြင့် normalize လုပ်ထားပြီး prediction covariance P ကို မထည့်ထားပါ။ ဒါကြောင့် fixed pixel radius တစ်ခုကို စမ်းထားခြင်းဟု မဖော်ပြသင့်ပါ။')+
        p('<b>Mahalanobis</b> က prediction uncertainty P နှင့် measurement uncertainty R နှစ်ခုလုံးကို စဉ်းစားသည်။ P အတွက် corrected covariance မဟုတ်ဘဲ လက်ရှိ prediction ၏ <span class="latin">errorCovPre</span> ကို သုံးထားသည်။')+
        note('Gate နှစ်ခုလုံး၏ cutoff သည် center coordinates 2 ခုအတွက် χ²(0.95, 2) = 5.991 ဖြစ်သည်။ ဒါက conventional model cutoff ဖြစ်ပြီး၊ ဒီ Kalman model က အမှန်တကယ် 95% coverage ရှိကြောင်း အတည်ပြုချက် မဟုတ်ပါ။')+
        p('Motion gates ကို second-stage low-confidence matching မှာသာ ထည့်ထားသည်။ High-score matching၊ track birth၊ confirmation၊ Q/R နှင့် buffer တို့ကို မပြောင်းထားပါ။ Parameter sweep နှင့် weighted motion/IoU cost fusion တို့ကိုလည်း မစမ်းထားပါ။'))

    def metric_rows(benchmark):
        out=[]
        for name in names:
            r=data[benchmark,name]
            out.append([letters[name]]+[f'{int(r[k]):,}' for k in ('FP','FN','IDSW','Frag')]+[f'{float(r[k]):.3f}' for k in ('IDF1','HOTA')]+[f'{int(r["low_visibility_matched"]):,}'])
        return out
    metric_headers=['နည်း','FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑','LV match']
    legend=p('A = IoU 0.10၊ B = IoU 0.15၊ C = IoU adaptive၊ D = Euclidean 0.10၊ E = Mahalanobis 0.10၊ F = Mahalanobis adaptive။')
    glossary=table(['Metric','ဖတ်ရမည့်ပုံစံ'],[
        ['FP / FN','မှားဖမ်းမှု / လူကိုမဖမ်းမိမှု။ နည်းလေ ကောင်းလေဖြစ်သည်။'],
        ['IDSW / Frag','ID ပြောင်းမှု / ခြေရာပြတ်တောက်မှု။ နည်းလေ ကောင်းလေဖြစ်သည်။'],
        ['IDF1 / HOTA','Identity tracking / overall detection-association အရည်အသွေး။ များလေ ကောင်းလေဖြစ်သည်။'],
        ['LV match','Visibility < 0.30 ရှိသော GT person-frame instances များအနက် CLEAR matching ဖြင့် match ရသည့် အရေအတွက်။']])
    page('၄။ MOT17 ရလဒ်နှင့် အဓိပ္ပာယ်',
        p('MOT17 ၏ scenes 7 ခု၊ frames 5,316 ခုကို စမ်းထားသည်။ အောက်ပါဇယားက combined results ဖြစ်ပြီး IDF1/HOTA ကို scene scores များ၏ ရိုးရိုးပျမ်းမျှဖြင့် မတွက်ထားပါ။')+
        table(metric_headers,metric_rows('MOT17'))+legend+
        '<h2>Baseline A နှင့် ယှဉ်ကြည့်ခြင်း</h2>'+
        ul(['Euclidean gate: FP 263 ခုလျော့သော်လည်း FN 474 ခုတိုးသည်။ IDF1 နှင့် HOTA နည်းနည်းကျသွားသည်။',
            'Mahalanobis gate: FP 13 ခုလျော့၊ FN 60 ခုတိုးသည်။ IDSW 1 ကြိမ်နှင့် Frag 4 ကြိမ်လျော့သော်လည်း IDF1/HOTA တိုးမလာပါ။',
            'Fixed floor 0.15: FP 237 ခုလျော့ပြီး FN 443 ခုတိုးသည်။ စမ်းထားသည့် MOT17 settings များထဲတွင် combined IDF1/HOTA အမြင့်ဆုံးဖြစ်သည်။ သို့သော် IDSW 11 ကြိမ်တိုးသည်။',
            'Adaptive floor: FP 198 ခုလျော့၊ FN 409 ခုတိုးသည်။ Fixed settings အားလုံးထက် ပိုကောင်းသောနည်းလမ်းဟု မသတ်မှတ်နိုင်ပါ။'])+
        glossary+
        note('FP လျော့ခြင်းတစ်ခုတည်းကို ကြည့်ပြီး tracking တိုးတက်သည်ဟု မကောက်ချက်ချပါ။ လူကို မလွတ်အောင် ဖမ်းနိုင်မှု၊ ID ဆက်ထိန်းနိုင်မှုနှင့် fragmentation တို့ကိုပါ တွဲကြည့်ရပါမည်။')+
        p('MOT17 တွင် low-visibility GT instances စုစုပေါင်း 31,625 ခုရှိသည်။ ဤနေရာမှ instances ဆိုသည်မှာ လူတစ်ယောက်ကို frame တစ်ခုတွင် တွေ့ရသည့်အကြိမ် ဖြစ်ပြီး သီးခြားလူအရေအတွက် မဟုတ်ပါ။'))

    page('၅။ MOT20 ရလဒ်နှင့် dataset ကွာခြားမှု',
        p('MOT20 ၏ scenes 4 ခု၊ frames 8,931 ခုကို ဖြည့်စွက်စမ်းသပ်ထားသည်။ Low-visibility GT instances စုစုပေါင်း 281,569 ခုရှိသည်။')+
        table(metric_headers,metric_rows('MOT20'))+legend+
        '<h2>Baseline A နှင့် ယှဉ်ကြည့်ခြင်း</h2>'+
        ul(['Euclidean gate: FP 2,075 ခုလျော့သော်လည်း FN 16,417 ခုတိုးသည်။ IDSW လျော့ပေမယ့် IDF1/HOTA ကျသွားသည်။',
            'Mahalanobis gate: FP 586 ခုလျော့၊ FN 4,599 ခုတိုးသည်။ Euclidean ထက် observation များကို ပိုထိန်းပေးသော်လည်း baseline ၏ IDF1/HOTA ကို မမီပါ။',
            'Fixed floor 0.15: FP 1,563 ခုလျော့သော်လည်း FN 15,267 ခုတိုးပြီး IDF1/HOTA ကျသည်။',
            'Adaptive floor: FP 1,547 ခုလျော့သော်လည်း FN 15,094 ခုတိုးသည်။ ဒီ simple policy က fixed 0.10 baseline ကို မမီပါ။',
            'Mahalanobis + adaptive: FP 1,877 ခုလျော့သော်လည်း FN 17,767 ခုတိုးသည်။ FP လျော့ခြင်းနှင့် overall quality တိုးခြင်း မတူကြောင်း ပြသသည်။'])+
        '<h2>Threshold experiment မှ သင်ခန်းစာ</h2>'+
        note('MOT17 တွင် floor 0.15 က IDF1/HOTA ပိုကောင်းသော်လည်း MOT20 တွင် floor 0.10 က ပိုကောင်းသည်။ Dataset တစ်ခုမှာ ကောင်းသည့် threshold ကို အခြား dataset အတွက် အလိုအလျောက် အကောင်းဆုံးဟု မယူဆသင့်ပါ။')+
        p('Low-score boxes ကို ပိုဖယ်လိုက်လျှင် FP နည်းလာနိုင်သည်။ သို့သော် အမှန်တကယ်လူ၏ confidence နိမ့်နေသော observations များကိုပါ ဖယ်မိလျှင် identity continuity ကျဆင်းနိုင်သည်။')+
        p('ဒီဇယားများကို မူလ paper ၏ benchmark scores သို့မဟုတ် အရင် appearance/low-birth experiments တို့နှင့် တိုက်ရိုက်ပေါင်းမပြပါနှင့်။ ယခုဇယားအားလုံးက တူညီသော core implementation နှင့် detections ပေါ်က controlled comparison ဖြစ်သည်။'))

    page('၆။ Gate က ဘာကို ပယ်မိသလဲ',
        p('မူလ baseline က ရွေးထားသော low-score outputs များကို GT နှင့် offline ပြန်စစ်ထားသည်။ GT ကို tracker ၏ ဆုံးဖြတ်ချက်များတွင် မသုံးထားပါ။ အောက်က အရေအတွက်များက baseline output တစ်ခုချင်းပေါ်တွင် gate သုံးလျှင် ပယ်မည်လားဆိုသည့် one-step စစ်ဆေးချက်ဖြစ်သည်။')+
        table(['Dataset','Baseline output အမျိုးအစား','စုစုပေါင်း','Euclidean ပယ်','Mahalanobis ပယ်'],[
            ['MOT17','အရင် frame နှင့် GT လူတူ ဆက်ချိတ်ထားမှု','6,878','77','6'],
            ['MOT17','CLEAR false positive','1,558','90','5'],
            ['MOT20','အရင် frame နှင့် GT လူတူ ဆက်ချိတ်ထားမှု','104,867','956','123'],
            ['MOT20','CLEAR false positive','6,004','314','36']])+
        p('Mahalanobis က Euclidean ပယ်မည့် useful same-GT observations များအနက် MOT17 တွင် 71 ခု၊ MOT20 တွင် 833 ခုကို လက်ခံထားနိုင်သည်။ သို့သော် geometrically plausible ဖြစ်သော FP အများစုကိုလည်း လက်ခံထားသည်။ ထို့ကြောင့် motion gate သည် လူ၏ identity ကို ခွဲပေးသော classifier မဟုတ်ပါ။')+
        note('Gate က ပယ်သော edge အရေအတွက်ကို FP လျော့သော အရေအတွက်ဟု မတွက်ရပါ။ Gate တစ်ခုကြောင့် track history ပြောင်းသွားလျှင် နောက် frame များ၏ matching လည်း ပြောင်းသွားနိုင်ပါသည်။')+
        '<h2>Observation တစ်ကြိမ်ပယ်မိရာမှ ဆက်တိုက်လွတ်သွားနိုင်ခြင်း</h2>'+
        table(['Frame','ပေးထားသော observation','IoU baseline / Mahalanobis','Euclidean'],[
            ['1-2','High-score boxes နှစ်ခု','Track 1 စတင်ပြီး confirm ဖြစ်','Track 1 စတင်ပြီး confirm ဖြစ်'],
            ['3','ရွေ့သွားသော low-score box','Track 1 ကို ဆက်ချိတ်','Gate က ပယ်'],
            ['4-5','Gate ဖြတ်နိုင်သည့် low-score boxes','Track 1 ကို ဆက်ချိတ်','Track က active မဟုတ်တော့လို့ low stage မစစ်'],
            ['6','High-score box','Track 1 ကို ဆက်ချိတ်','High-score association ဖြင့် Track 1 ပြန်ချိတ်']])+
        p('ဒီ constructed toy test မှာ Euclidean gate rejection တစ်ကြိမ်ကြောင့် low outputs သုံးကြိမ် လွတ်သွားသည်။ Code ထဲက lifecycle effect ကို အတည်ပြုသည့် mechanism test ဖြစ်ပြီး၊ real dataset ၏ FN အားလုံးကို ဒီအကြောင်းရင်းတစ်ခုတည်းကြောင့်ဟု သက်သေပြခြင်း မဟုတ်ပါ။'))

    page('၇။ မူရင်း frame ပေါ်က evidence',
        p(f'MOT17-02 scene ၏ frame {case["frame"]}၊ track {case["track_id"]} သည် အရင် frame နှင့် GT လူတူကို ဆက်ချိတ်ထားသော baseline observation ဖြစ်သည်။ အောက်ပါပုံကို gate နှစ်ခု၏ ကွာခြားချက် ရှင်းပြရန် ရွေးထားခြင်းဖြစ်ပြီး dataset အားလုံးကို ကိုယ်စားပြုသော sample မဟုတ်ပါ။')+
        f'<figure class="case"><img src="data:image/png;base64,{case_data}" alt="မူရင်း frame ပေါ်က Euclidean နှင့် Mahalanobis gate evidence"><figcaption>အဝါရောင် dashed circle = R-only Euclidean gate၊ စိမ်းပြာရောင် = P + R Mahalanobis gate၊ ပန်းရောင် box = low-score detection၊ အဖြူ dotted box = GT လူ၏ box။</figcaption></figure>'+
        table(['စစ်ထားသောအချက်','တန်ဖိုး / ဆုံးဖြတ်ချက်'],[
            ['Detection score / IoU',f'{float(case["score"]):.3f} / {float(case["iou"]):.3f}'],
            ['Euclidean d²',f'{float(case["euclidean_d2"]):.3f} > 5.991 ဖြစ်၍ ပယ်မည်'],
            ['Mahalanobis d²',f'{float(case["mahalanobis_d2"]):.3f} < 5.991 ဖြစ်၍ လက်ခံမည်']])+
        p('Detected center သည် Euclidean စက်ဝိုင်းအပြင်ဘက်ရောက်နေသော်လည်း Kalman prediction uncertainty ကိုပါ ထည့်စဉ်းစားသော gate အတွင်း ရှိနေသည်။ ဒီ case မှာ uncertainty ထည့်ခြင်းက useful observation ကို ထိန်းပေးနိုင်ကြောင်း ပြသည်။')+
        '<div class="small">တစ်ခါတလေ Mahalanobis က useful observation ကိုပါ ပယ်မိသော case နှင့် FP ကို ပယ်သော case များလည်း ရှိသည်။ အခြား evidence ပုံများကို results/case_figures/ တွင် ထည့်ထားသည်။</div>')

    page('၈။ ကောက်ချက်၊ ကန့်သတ်ချက်နှင့် တင်ပြရန်အစီအစဉ်',
        '<h2>အထောက်အထားနှင့် ကိုက်ညီသော ကောက်ချက်</h2>'+
        ul(['တူညီသော confidence policy နှင့် ယှဉ်လျှင် စမ်းထားသော Euclidean/Mahalanobis hard gates များက FP လျော့ပေမယ့် combined IDF1/HOTA မတိုးလာပါ။',
            'Prediction covariance P ကို မထည့်သော Euclidean control သည် ဒီ setting မှာ ပိုတင်းကျပ်သည်။ Mahalanobis က useful observations တချို့ကို ပိုကယ်နိုင်သော်လည်း nearby wrong-person boxes ကို အမြဲခွဲမရပါ။',
            'Useful observation ကို ပယ်မိခြင်းနှင့် low-score updates ဆက်ပြတ်သွားနိုင်သော lifecycle effect တို့က ရလဒ် tradeoff ကို ရှင်းပြပေးသည်။',
            'လက်ရှိ simple adaptive confidence policy သည် fixed settings အားလုံးထက် dataset နှစ်ခုလုံးတွင် မကောင်းနိုင်သေးပါ။'])+
        '<h2>စမ်းသပ်မှု၏ ကန့်သတ်ချက်များ</h2>'+
        p('ဒီ Kalman model ၏ selected baseline low outputs 130,226 ခုလုံးတွင် center covariance S သည် x/y variance တူပြီး cross-covariance သုညဖြစ်သည်။ ဒါကြောင့် ဒီ implementation မှာ Mahalanobis သည် ဦးတည်ချက်အလိုက် ellipse မဟုတ်ဘဲ radius ပြောင်းသော circle အဖြစ် ဖြစ်နေသည်။ Mahalanobis ၏ ယေဘုယျကန့်သတ်ချက်ဟု မယူဆရပါ။')+
        p('ရွေးထားပြီးသား baseline samples တွင် Mahalanobis radius သည် R-only radius ၏ 1.482-2.341 ဆဖြစ်သည်။ ဒီ pass/rejection data သည် IoU/score selection ပြီးသား data ဖြစ်လို့ unbiased covariance calibration အဖြစ် မသုံးနိုင်ပါ။')+
        p('Parameter sweep၊ unseen-data generalization၊ statistical significance သို့မဟုတ် motion-cost fusion အားလုံးအတွက် အထွေထွေကောက်ချက်တို့ကို မတင်ပြထားပါ။ နောက်ထပ် Q/R calibration သို့မဟုတ် adaptive policy အသစ်ရေးမည်ဆိုလျှင် သီးခြား protocol နှင့် validation data လိုအပ်ပါမည်။')+
        '<h2>Professor ကို ရှင်းပြရန် အစဉ်</h2>'+
        ul(['ကိုယ့် detector၊ Kalman state နှင့် active/lost/tentative lifecycle ကို အရင်ပြပါ။',
            'တူညီသော detections ဖြင့် နည်းလမ်း ၆ ခု စမ်းထားပုံနှင့် metrics အဓိပ္ပာယ်ကို ပြပါ။',
            'Euclidean နှင့် Mahalanobis က useful observations ကို ဘယ်လိုကွာခြားစွာ ပယ်သလဲကို frame evidence နှင့် ရှင်းပြပါ။',
            'Toy cascade နှင့် real-sequence results ကို ခွဲပြပြီး fixed/adaptive threshold ရဲ့ dataset အလိုက် tradeoff ကို နိဂုံးချပါ။'])+
        '<div class="small"><b>စစ်ဆေးပြီးသောအချက်များ:</b> Original tracker နှင့်တူကြောင်း replay controls 33 ခု၊ metric rows 78 ခု၊ aggregate counts နှင့် audited IDF1 ကို စစ်ထားသည်။ Frozen original project sources မပြောင်းထားပါ။<br><b>မူရင်းနည်းပညာကိုးကားချက်များ:</b> <a href="https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html">OpenCV KalmanFilter covariance</a>၊ <a href="https://raw.githubusercontent.com/nwojke/deep_sort/master/deep_sort/kalman_filter.py">Position-only χ² gate reference</a>။<br><b>ရလဒ်နှင့် code:</b> results/combined_metrics.csv၊ results/metrics.csv၊ tracker_variant.py၊ run_study.py၊ diagnose.py၊ cascade_control.py။ ပြန် run ရန် README.txt ကို ဖတ်ပါ။</div>')

    assert len(pages)==8
    css=f'''@font-face{{font-family:ReportMyanmar;src:url(data:font/ttf;base64,{font_data}) format("truetype");font-weight:400;}}
    @font-face{{font-family:ReportMyanmar;src:url(data:font/ttf;base64,{bold_data}) format("truetype");font-weight:600 900;}}
    *{{box-sizing:border-box}}body{{margin:0;background:#e9eef2;color:#193046;font-family:ReportMyanmar,"Noto Sans Myanmar",sans-serif;font-size:10pt;line-height:1.72}}
    .page{{width:210mm;min-height:297mm;padding:15mm 17mm 17mm;margin:9mm auto;background:white;position:relative}}
    header{{display:flex;justify-content:space-between;font-size:8pt;color:#52717c;border-bottom:1px solid #cbd9de;padding-bottom:3mm;margin-bottom:4mm}}
    h1{{font-size:16pt;line-height:1.55;margin:0 0 4mm;color:#174f60}}h2{{font-size:11.5pt;line-height:1.6;color:#16766f;margin:4mm 0 2mm}}
    p{{margin:2mm 0 2.4mm}}ul{{padding-left:5mm;margin:2mm 0 3mm}}li{{padding-left:1mm;margin-bottom:2mm}}
    .note{{background:#eaf5f2;border-left:3px solid #1a8b7f;padding:3mm 4mm;margin:3mm 0;break-inside:avoid}}
    table{{width:100%;border-collapse:collapse;margin:3mm 0;font-size:8.4pt;line-height:1.6;break-inside:avoid}}
    th{{text-align:left;background:#214e60;color:white;padding:2.2mm 2mm;font-weight:600}}td{{padding:1.6mm 2mm;border-bottom:1px solid #d4e0e5;vertical-align:top}}tr:nth-child(even){{background:#f2f6f8}}
    .formula{{font-family:Arial,ReportMyanmar,sans-serif;background:#f3f6fa;padding:3mm 5mm;line-height:1.75;font-size:11pt;margin:3mm 0;border-radius:2mm}}
    .pipeline{{background:#214e60;color:white;padding:4mm;line-height:1.9;margin:3mm 0;border-radius:2mm}}
    .eyebrow{{font-family:Arial,sans-serif;font-size:8.5pt;letter-spacing:.5px;color:#60808c;margin-bottom:3mm}}.latin{{font-family:Arial,ReportMyanmar,sans-serif}}
    .small{{font-size:8.2pt;line-height:1.65;color:#48616c}}figure{{margin:2mm 0;break-inside:avoid}}figure img{{display:block;width:100%;height:auto}}figcaption{{font-size:8.4pt;color:#48616c;line-height:1.65;margin-top:1mm}}
    .case img{{max-height:135mm;width:100%;object-fit:contain}}a{{color:#16766f}}footer{{position:absolute;bottom:8mm;left:17mm;right:17mm;border-top:1px solid #cbd9de;padding-top:2mm;color:#66808d;font-size:7pt;display:flex;justify-content:space-between}}
    @page{{size:A4;margin:0}}@media print{{body{{background:white}}.page{{margin:0;min-height:297mm;break-after:page}}.page:last-child{{break-after:auto}}}}
    '''
    document='<!doctype html><html lang="my"><meta charset="utf-8"><title>ByteTrack Professor Feedback - မြန်မာအစီရင်ခံစာ</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
    output=ROOT/'report_burmese.html';output.write_text(document)
    # Plain-text copy retains tables and all substantive Burmese content.
    from html.parser import HTMLParser
    class Text(HTMLParser):
        def __init__(self):super().__init__();self.output=[]
        def handle_starttag(self,tag,attrs):
            if tag in ('p','li','h1','h2','tr','div','section','figcaption','header','footer'):self.output.append('\n')
            if tag in ('td','th'):self.output.append(' | ')
            if tag=='br':self.output.append('\n')
        def handle_data(self,data):self.output.append(data)
    parser=Text();parser.feed(''.join(pages))
    (ROOT/'report_burmese.txt').write_text(''.join(parser.output).strip()+'\n')
    PDF_DIR.mkdir(parents=True,exist_ok=True)
    print(json.dumps(dict(html=str(output),text=str(ROOT/'report_burmese.txt'),pdf=str(PDF_DIR/'ByteTrack_Professor_Feedback_Report_Burmese.pdf'),pages=8),ensure_ascii=False))


if __name__=='__main__':main()
