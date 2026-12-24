"""Four-page plain-language Burmese companion to the detailed research report."""
import base64
import csv
import io
import json
from pathlib import Path
from html.parser import HTMLParser
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
WORKSPACE=HERE.parents[2]


def p(s):return '<p>'+s+'</p>'
def box(s):return '<div class="note">'+s+'</div>'
def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def main():
    rows=list(csv.DictReader((ROOT/'combined_metrics.csv').open()))
    data={(r['benchmark'],r['variant']):r for r in rows}
    fonts=[]
    for i,weight in ((6,'400'),(1,'600 900')):
        f=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=i)
        b=io.BytesIO();f.save(b)
        fonts.append(f'@font-face{{font-family:EasyMyanmar;src:url(data:font/ttf;base64,{base64.b64encode(b.getvalue()).decode()}) format("truetype");font-weight:{weight};}}')
    pages=[]
    def page(title,body):
        n=len(pages)+1
        pages.append(f'<section class="page"><header>ByteTrack research ကို အလွယ်နားလည်ရန်</header><h1>{title}</h1>{body}<footer>ရိုးရှင်းသော မြန်မာရှင်းလင်းချက် <span>{n} / 4</span></footer></section>')
    page('၁။ ကျွန်မတို့ ဘာကို လုပ်နေတာလဲ',
        p('ဗီဒီယိုထဲက လူတစ်ယောက်ကို <b>frame များတစ်လျှောက် ID တစ်ခုတည်းနဲ့ ဆက်မှတ်နိုင်ဖို့</b> tracker တည်ဆောက်ထားပါတယ်။')+
        box('<b>ဥပမာ</b><br>လူတစ်ယောက်ကို ID 7 ပေးထားတယ်။ တခြားလူနောက်မှာ ခဏကွယ်ပြီး ပြန်ပေါ်လာရင်လည်း အဲဒီလူကို ID 7 နဲ့ပဲ ဆက်မှတ်ချင်တာပါ။')+
        '<h2>စနစ်ထဲက အဓိက အဆင့် ၄ ဆင့်</h2>'+
        table(['အဆင့်','လွယ်လွယ်ပြောရရင်'],[
            ['YOLO detection','ပုံထဲမှာ လူရှိတဲ့နေရာကို box နဲ့ရှာပေးတယ်။'],
            ['Kalman prediction','လူက နောက် frame မှာ ဘယ်နေရာရောက်မလဲ ခန့်မှန်းတယ်။'],
            ['Matching','အခုတွေ့တဲ့ box က အရင်လူပဲလားဆိုတာ ဆက်ချိတ်တယ်။'],
            ['Tracking output','အဲဒီလူအတွက် ID ပါတဲ့ box ကို ပြတယ်။']])+
        '<h2>ရလဒ်ဖတ်ဖို့ သိထားရမယ့် စကားလုံးများ</h2>'+
        table(['စကားလုံး','အဓိပ္ပာယ်'],[
            ['FP','မှားဖမ်းမှု။ ဥပမာ box က တကယ့်လူနဲ့ လုံလောက်စွာ မကိုက်ဘူး။'],
            ['FN','လူရှိပေမယ့် မဖမ်းမိတာ။'],
            ['ID switch','လူတစ်ယောက်ရဲ့ ID က ပြောင်းသွားတာ။'],
            ['IDF1 / HOTA','Tracking အရည်အသွေးကို တိုင်းတဲ့ scores။ များလေကောင်းလေ။']])+
        p('Professor ရဲ့ အဓိကလိုချင်တာက <b>ကိုယ့် code ဘယ်လိုအလုပ်လုပ်သလဲ၊ ဘာကြောင့်မှားသလဲ၊ ပြောင်းလိုက်တဲ့အချက်က ဘာအကျိုးရှိသလဲ</b> ဆိုတာကို စမ်းသပ်ပြီး ရှင်းပြနိုင်ဖို့ပါ။'))

    svg='''<svg viewBox="0 0 650 210" role="img" aria-label="ခန့်မှန်းရာနေရာနှင့် အမှန်တွေ့ရာနေရာ ဥပမာပုံ">
      <rect x="1" y="1" width="648" height="208" rx="12" fill="#f0f6f8"/>
      <circle cx="230" cy="105" r="88" fill="#e0f1ed" stroke="#16887e" stroke-width="3"/>
      <circle cx="230" cy="105" r="48" fill="none" stroke="#d59e34" stroke-width="3" stroke-dasharray="8 5"/>
      <path d="M220 105h20 M230 95v20" stroke="#23485d" stroke-width="4"/>
      <circle cx="295" cy="80" r="6" fill="#bc4f68"/>
      <line x1="298" y1="80" x2="374" y2="55" stroke="#bc4f68"/>
      <text x="385" y="55" font-size="16" fill="#76384b" font-family="EasyMyanmar">လက်ရှိတွေ့တဲ့နေရာ</text>
      <line x1="225" y1="110" x2="120" y2="165" stroke="#23485d"/>
      <text x="15" y="185" font-size="16" fill="#23485d" font-family="EasyMyanmar">ခန့်မှန်းထားတဲ့နေရာ</text>
      <text x="385" y="115" font-size="14" fill="#94661d" font-family="EasyMyanmar">အဝါ: Euclidean gate</text>
      <text x="385" y="157" font-size="14" fill="#126d64" font-family="EasyMyanmar">အစိမ်း: uncertainty ပါတဲ့ gate</text>
    </svg>'''
    page('၂။ Motion gate ဆိုတာ ဘာလဲ',
        p('<b>Gate</b> ဆိုတာ ချိတ်ဆက်မယ့် box ကို လက်ခံမလား၊ ပယ်မလား စစ်တဲ့ စည်းမျဉ်းပါ။ ဒီ experiment မှာ low-confidence matching အဆင့်မှာ ထည့်စမ်းထားပါတယ်။')+
        table(['နည်းလမ်း','လွယ်လွယ်နားလည်ရန်'],[
            ['Euclidean control','ခန့်မှန်းထားတဲ့နေရာနဲ့ ဘယ်လောက်ဝေးသလဲ စစ်တယ်။ Prediction covariance P ကို မထည့်ဘူး။'],
            ['Mahalanobis','အကွာအဝေးအပြင် ခန့်မှန်းချက် ဘယ်လောက်လွဲနိုင်သလဲဆိုတဲ့ uncertainty ကိုပါ ထည့်စဉ်းစားတယ်။']])+
        svg+
        '<div class="small">ဒီပုံက အယူအဆရှင်းပြတဲ့ ဥပမာပါ။ တကယ့် frame တစ်ခုရဲ့ တိုင်းတာချက် မဟုတ်ပါ။</div>'+
        p('ခန့်မှန်းချက် မသေချာရင် Mahalanobis က ဒီ model မှာ ပိုကျယ်တဲ့ အဝန်းအဝိုင်းနဲ့ စဉ်းစားပေးနိုင်ပါတယ်။ အဲဒီအတွက် Euclidean ပယ်မယ့် မှန်ကန်တဲ့ box တချို့ကို ကယ်နိုင်ပါတယ်။')+
        box('<b>ဒါပေမယ့် အမြဲမမှန်ပါဘူး။</b><br>တခြားလူတစ်ယောက်ရဲ့ box ကလည်း ခွင့်ပြုထားတဲ့အဝန်းထဲ ရှိနေနိုင်ပါတယ်။ နေရာနီးတာတစ်ခုတည်းနဲ့ လူတူလားဆိုတာ အမြဲခွဲမရပါဘူး။')+
        p('ဒီ control ရဲ့ Euclidean distance ကို measurement-noise scale နဲ့ normalize လုပ်ထားပါတယ်။ Fixed pixel radius တစ်ခုကိုသာ စမ်းထားတာ မဟုတ်ပါဘူး။'))

    comparison=[]
    for dataset in ('MOT17','MOT20'):
        base=data[dataset,'iou010']
        for mode,label in (('euclidean010','Euclidean'),('mahalanobis010','Mahalanobis')):
            r=data[dataset,mode]
            comparison.append([dataset+' / '+label,f'{int(base["FP"])-int(r["FP"]):,} ခုလျော့',f'{int(r["FN"])-int(base["FN"]):,} ခုတိုး'])
    page('၃။ စမ်းကြည့်တော့ ဘာတွေ့သလဲ',
        p('MOT17 နဲ့ MOT20 ရဲ့ <b>11 scenes၊ 14,247 frames</b> ကို စမ်းထားပါတယ်။ အောက်ကရလဒ်တွေက confidence floor 0.10 တူတူမှာ IoU baseline နဲ့ နှိုင်းယှဉ်ထားတာပါ။')+
        table(['နည်းလမ်း','မှားဖမ်းမှု FP','လူလွတ်မှု FN'],comparison)+
        box('<b>ဖတ်ရမယ့်ပုံစံ</b><br>MOT17 မှာ Euclidean gate က မှားဖမ်းမှု 263 ခုကို လျှော့ပေးပေမယ့်၊ လူမဖမ်းမိမှု 474 ခု ပိုများလာပါတယ်။ ဒါကြောင့် FP လျော့တာတစ်ခုတည်းကို အောင်မြင်မှုလို့ မယူပါဘူး။')+
        p('တူညီတဲ့ confidence policy နဲ့ယှဉ်ရင် စမ်းထားတဲ့ motion gates တွေကြောင့် combined IDF1/HOTA က dataset နှစ်ခုလုံးမှာ တိုးမလာပါဘူး။')+
        '<h2>တစ်ကြိမ်ပယ်မိရင် နောက် frames တွေပါ ဘာကြောင့်လွတ်သလဲ</h2>'+
        table(['Toy test အဆင့်','Euclidean နည်းမှာ ဖြစ်ပုံ'],[
            ['Frame 1-2','High-score boxes နဲ့ track ကို စတင်ပြီး confirm လုပ်ထားတယ်။'],
            ['Frame 3','Gate က low-score observation တစ်ခုကို ပယ်လိုက်တယ်။'],
            ['Frame 4-5','Track က active မဟုတ်တော့လို့ low-score stage က မစစ်တော့ဘူး။'],
            ['Frame 6','High-score box ပြန်ရတော့ အရင် ID နဲ့ ပြန်ချိတ်နိုင်တယ်။']])+
        p('လက်ရှိ core code မှာ low-score matching ကို <b>အရင် frame မှာ တွေ့ထားတဲ့ track</b> အတွက်ပဲ လုပ်ပါတယ်။ ဒါကြောင့် observation တစ်ခုကို ပယ်မိခြင်းက နောက် observations တွေကိုပါ ဆက်လွတ်စေနိုင်ပါတယ်။')+
        '<div class="small">အထက်က toy test က code mechanism ကို သက်သေပြတာပါ။ Real-data FN အားလုံးက ဒီအကြောင်းရင်းတစ်ခုတည်းကြောင့်လို့ မဆိုလိုပါ။</div>')

    page('၄။ Threshold နဲ့ နောက်ဆုံးကောက်ချက်',
        '<h2>Confidence threshold ကို ရိုးရိုးဥပမာနဲ့ ကြည့်မယ်</h2>'+
        p('Detection box တစ်ခုရဲ့ score က <b>0.12</b> လို့ ယူဆကြည့်ပါ။')+
        table(['စည်းမျဉ်း','Score 0.12 box အတွက်'],[
            ['Floor 0.10','Score စည်းမျဉ်းကို ဖြတ်နိုင်တယ်။ Matching စစ်ဖို့ ဆက်သွားနိုင်တယ်။'],
            ['Floor 0.15','Score မပြည့်လို့ ပယ်မယ်။']])+
        p('Score မြင့်မှ လက်ခံလျှင် မှားတဲ့ boxes တချို့ကို ဖယ်နိုင်ပါတယ်။ သို့သော် ကွယ်နေတဲ့လူ၊ ပုံသေးတဲ့လူတွေရဲ့ score လည်း နိမ့်နေနိုင်လို့ လူမှန်ကိုပါ လွတ်နိုင်ပါတယ်။')+
        '<h2>Adaptive ဆိုတာ</h2>'+
        box('နောက်ဆုံး high-score match ရခဲ့တာ <b>2 frames ထက် မကျော်သေးရင် floor 0.10</b> သုံးတယ်။<br>အဲဒီထက်ကြာလာရင် <b>floor 0.15</b> နဲ့ ပိုတင်းကျပ်စွာ စစ်တယ်။')+
        p('ဒီ simple adaptive policy ကလည်း dataset နှစ်ခုလုံးအတွက် အကောင်းဆုံး မဖြစ်ခဲ့ပါဘူး။ Fixed 0.10 နဲ့ 0.15 ကို နှိုင်းယှဉ်ရာမှာ MOT17 က 0.15 နဲ့ IDF1/HOTA ပိုကောင်းပြီး MOT20 က 0.10 နဲ့ ပိုကောင်းပါတယ်။')+
        '<h2>Professor ကို ပြောပြနိုင်တဲ့ အဓိကအချက် ၃ ချက်</h2>'+
        '<ol><li>ကိုယ့် tracker ရဲ့ detection၊ prediction နဲ့ matching အဆင့်တွေကို ရှင်းပြနိုင်ပါပြီ။</li><li>Motion gate က မှားတဲ့ boxes ကိုသာမက မှန်တဲ့ observations ကိုပါ ပယ်နိုင်ကြောင်း စစ်ထားပါတယ်။</li><li>Uncertainty ထည့်စဉ်းစားခြင်းနဲ့ threshold ပြောင်းခြင်းတို့မှာ FP/FN tradeoff ရှိပြီး အမြဲပိုကောင်းမလာကြောင်း တွေ့ထားပါတယ်။</li></ol>')
    # Complete the last page without adding a new conceptual section.
    pages[-1]=pages[-1].replace('</ol>', '</ol>'+box('<b>ပြောပြရန် စာကြောင်းတို</b><br>“ကျွန်မက core tracker ကို ကိုယ်ပိုင် code နဲ့ တည်ဆောက်ပြီး motion gates နဲ့ confidence thresholds ကို ခွဲစမ်းထားပါတယ်။ Gate က useful observations ကိုပါ ပယ်မိနိုင်လို့၊ false positives လျော့သော်လည်း overall tracking မတိုးတက်နိုင်ကြောင်း တွေ့ရပါတယ်။”')+
        '<div class="small">ဒီရလဒ်တွေက အရင်ကစစ်ထားပြီးသား development datasets ပေါ်က ရလဒ်တွေပါ။ မမြင်ဖူးသေးတဲ့ ဒေတာပေါ်မှာ ပိုကောင်းမယ်လို့ မအတည်ပြုရသေးပါ။ အသေးစိတ်ကိန်းဂဏန်းနဲ့ evidence ပုံတွေကို 8-page မြန်မာ report မှာ ဆက်ဖတ်နိုင်ပါတယ်။</div>')
    css=''.join(fonts)+'''*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#1e3949;font-family:EasyMyanmar,sans-serif;font-size:11.4pt;line-height:1.85}.page{width:210mm;min-height:297mm;padding:15mm 17mm 18mm;margin:8mm auto;background:white;position:relative}header{font-size:8.5pt;color:#68818b;border-bottom:1px solid #d1dfe4;padding-bottom:3mm;margin-bottom:5mm}h1{font-size:19pt;line-height:1.5;color:#195566;margin:0 0 5mm}h2{font-size:12.5pt;line-height:1.65;color:#188278;margin:4mm 0 2mm}p{margin:2mm 0 3mm}.note{padding:3mm 4mm;border-left:3px solid #1b8b80;background:#edf7f4;margin:3mm 0;break-inside:avoid}table{border-collapse:collapse;width:100%;font-size:10pt;line-height:1.75;margin:3mm 0;break-inside:avoid}th{background:#23566a;color:white;text-align:left;padding:2mm}td{padding:2mm;border-bottom:1px solid #d5e1e5;vertical-align:top}tr:nth-child(even){background:#f3f7f9}ol{padding-left:6mm;margin:2mm 0}li{padding-left:1mm;margin:2mm 0}.small{font-size:9pt;line-height:1.75;color:#566e79}svg{display:block;width:100%;margin:3mm 0}footer{position:absolute;bottom:8mm;left:17mm;right:17mm;font-size:8pt;display:flex;justify-content:space-between;border-top:1px solid #d1dfe4;padding-top:2mm;color:#6b818b}@page{size:A4;margin:0}@media print{body{background:white}.page{margin:0;break-after:page}.page:last-child{break-after:auto}}'''
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><title>ByteTrack Research - အလွယ်နားလည်ရန်</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
    (ROOT/'report_burmese_easy.html').write_text(doc)
    class Text(HTMLParser):
        def __init__(self):super().__init__();self.text=[]
        def handle_starttag(self,tag,attrs):
            if tag in ('p','h1','h2','div','li','tr','section','footer','header'):self.text.append('\n')
            if tag in ('td','th'):self.text.append(' | ')
            if tag=='br':self.text.append('\n')
        def handle_data(self,text):self.text.append(text)
    parser=Text();parser.feed(''.join(pages));(ROOT/'report_burmese_easy.txt').write_text(''.join(parser.text).strip()+'\n')
    print(json.dumps(dict(pages=len(pages),html=str(ROOT/'report_burmese_easy.html'),pdf=str(WORKSPACE/'output/pdf/ByteTrack_Research_Easy_Burmese.pdf'))))


if __name__=='__main__':main()
