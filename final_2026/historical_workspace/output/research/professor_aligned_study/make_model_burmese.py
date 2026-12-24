"""Model-level Burmese guide grounded in the actual detector/tracker code."""
import base64
import csv
import io
import json
from html.parser import HTMLParser
from pathlib import Path
from fontTools.ttLib import TTFont

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'
WORKSPACE=HERE.parents[2]
TOTAL=12


def p(s):return '<p>'+s+'</p>'
def box(s):return '<div class="note">'+s+'</div>'
def example(s):return '<div class="example"><b>ကိန်းဂဏန်းဥပမာ</b><br>'+s+'</div>'
def formula(s):return '<div class="formula">'+s+'</div>'
def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
def ul(items):return '<ul>'+''.join('<li>'+x+'</li>' for x in items)+'</ul>'


def main():
    fonts=[]
    for index,weight in ((6,'400'),(1,'600 900')):
        f=TTFont('/System/Library/Fonts/NotoSansMyanmar.ttc',fontNumber=index)
        stream=io.BytesIO();f.save(stream)
        fonts.append(f'@font-face{{font-family:ModelMyanmar;src:url(data:font/ttf;base64,{base64.b64encode(stream.getvalue()).decode()}) format("truetype");font-weight:{weight};}}')
    pages=[]
    def page(title,body):
        i=len(pages)+1
        pages.append(f'<section class="page"><header>ByteTrack-style tracker · Model နှင့် process အလွယ်လမ်းညွှန်</header><h1>{title}</h1>{body}<footer>ကိုယ်ပိုင် OpenCV / YOLOX-S / Kalman tracker <span>{i} / {TOTAL}</span></footer></section>')

    page('၁။ ဒီ system ထဲမှာ model တစ်ခုတည်းလား',
        p('ဗီဒီယိုထဲက လူတစ်ယောက်ကို ID တစ်ခုတည်းနဲ့ ဆက်မှတ်ဖို့ <b>အပိုင်းအမျိုးမျိုး</b> ပေါင်းသုံးထားပါတယ်။ YOLO model တစ်ခုတည်းက tracking အားလုံးကို လုပ်ပေးတာ မဟုတ်ပါဘူး။')+
        table(['အပိုင်း','သင့် project မှာ သုံးထားတာ','အဓိကအလုပ်'],[
            ['Detection model','Pretrained YOLOX-S ONNX','လက်ရှိပုံထဲက လူနှင့် box ကို ရှာပေးတယ်။'],
            ['Motion model','OpenCV Kalman Filter','အရင် track history ကနေ နောက်နေရာကို ခန့်မှန်းတယ်။'],
            ['Matching algorithm','IoU + Hungarian assignment','လက်ရှိ box ကို ဘယ် track ID နဲ့ ဆက်ချိတ်မလဲ ရွေးတယ်။'],
            ['Track rules','Tentative / active / lost','ဘယ်အချိန် ID စမလဲ၊ ထိန်းမလဲ၊ ဖယ်မလဲ ဆုံးဖြတ်တယ်။']])+
        '<div class="flow"><div>ဗီဒီယို frame</div><span>↓</span><div>YOLOX-S → boxes + scores</div><span>↓</span><div>Kalman prediction + matching</div><span>↓</span><div>ID ပါသော tracking output</div></div>'+
        box('<b>မှတ်ရလွယ်တဲ့ စာကြောင်း</b><br>YOLO က “ဘယ်မှာ လူရှိသလဲ” ရှာတယ်။ Kalman က “ဘယ်ကို ရွေ့လာမလဲ” ခန့်မှန်းတယ်။ Matching က “အရင်လူ ဘယ်သူနဲ့ ဆက်ချိတ်မလဲ” ရွေးတယ်။')+
        p('ဒီ report က သင့် code ထဲမှာ တကယ်သုံးထားတဲ့ model နှင့် settings ကို ရှင်းပြတာပါ။ Official ByteTrack implementation နဲ့ အသေးစိတ်တူညီသည့် replica အဖြစ် မသတ်မှတ်ထားပါ။')+
        '<div class="small">နောက်စာမျက်နှာများက ကိန်းဂဏန်းဥပမာများကို သင်ယူရန်အတွက် သတ်မှတ်ထားသည်။ နောက်ဆုံး experimental results ဇယားကိုသာ real experiments မှ ရယူထားသည်။</div>')

    page('၂။ YOLOX-S ကို ပုံ ဘယ်လိုပေးသလဲ',
        p('သင့် code က <b>object_detection_yolox_2022nov.onnx</b> ကို OpenCV DNN ဖြင့် ဖွင့်ထားပါတယ်။ OpenCV Zoo က ပေးထားသော YOLOX-S detector ကို inference အတွက် သုံးတာပါ။ ဒီ experiment မှာ model ကို ပြန် train မလုပ်ထားပါ။')+
        '<h2>ပုံအရွယ်အစား ပြင်ဆင်ခြင်း</h2>'+
        example('မူရင်းပုံက 1920 × 1080 pixels ဖြစ်တယ်ဆိုပါစို့။<br>Scale = min(640/1920, 640/1080) = 1/3<br>Resize ပြီးရင် 640 × 360 ဖြစ်မယ်။<br>အောက်ဘက်မှာ padding ဖြည့်ပြီး 640 × 640 input ပြုလုပ်မယ်။')+
        '<div class="resize"><div><b>မူရင်းပုံ</b><br>1920 × 1080</div><span>→</span><div><b>Resize</b><br>640 × 360</div><span>→</span><div><b>Padding</b><br>640 × 640</div></div>'+
        ul(['ပုံရဲ့ width/height အချိုးကို ထိန်းထားလို့ လူပုံကို ဆွဲရှည်မသွားစေပါဘူး။',
            'Resize ပုံကို input canvas ရဲ့ အပေါ်ဘယ်ထောင့်မှာ ထည့်ပြီး ကျန်နေရာကို pixel value 114 ဖြင့် ဖြည့်ပါတယ်။',
            'OpenCV ပုံရဲ့ BGR channels ကို RGB အဖြစ် ပြောင်းပြီး network ထဲပေးပါတယ်။ ဒီ adapter မှာ 255 နဲ့စားတဲ့ preprocessing မထည့်ထားပါ။'])+
        '<h2>Box ကို မူရင်းပုံအရွယ်အစားသို့ ပြန်ပြောင်းခြင်း</h2>'+
        example('640 input ထဲက x coordinate = 200 ဆိုပါစို့။<br>Original x = 200 ÷ (1/3) = 600 pixels။')+
        box('ပုံငယ်ထဲက box coordinates ကို မူရင်းပုံ coordinates အဖြစ် ပြန်ပြောင်းပြီးမှ tracker ထဲကို ပေးပါတယ်။ Tracking နဲ့ GT evaluation တို့က မူရင်းပုံ coordinate space ကို သုံးထားပါတယ်။')+
        '<div class="small">သက်ဆိုင်ရာ code: custom_opencv_tracker/demo.py → YoloXDetector.detect()</div>')

    page('၃။ YOLOX-S အတွင်းပိုင်းကို အလွယ်နားလည်ရန်',
        p('Detector ကို အပိုင်း ၃ ပိုင်းနဲ့ စဉ်းစားနိုင်ပါတယ်။ အောက်က architecture ရှင်းလင်းချက်က YOLOX ရဲ့ မူရင်း model design ကို အခြေခံထားပါတယ်။')+
        table(['အပိုင်း','အလုပ်','ဥပမာနဲ့ နားလည်ရန်'],[
            ['Backbone: CSPDarknet','ပုံထဲက features များ ထုတ်ယူတယ်။','အနားသတ်၊ ပုံသဏ္ဌာန်နှင့် လူဖြစ်နိုင်တဲ့ pattern တွေ ရှာတယ်။'],
            ['Neck: PAN / FPN','အရွယ်အစားမတူတဲ့ feature maps တွေ ပေါင်းစပ်တယ်။','သေးတဲ့လူအတွက် အသေးစိတ်နဲ့ ကြီးတဲ့လူအတွက် ကျယ်တဲ့ context ကို ဆက်စပ်ပေးတယ်။'],
            ['Decoupled head','Class၊ box နှင့် objectness ဆိုင်ရာ output branches တွေ ထုတ်တယ်။','ဘာ object လဲ၊ ဘယ် box လဲ၊ object ရှိနိုင်သလား ခွဲတွက်တယ်။']])+
        '<h2>640 input အတွက် scale ၃ မျိုး</h2>'+
        table(['Stride','Feature grid','Candidate locations'],[
            ['8','80 × 80','6,400'],['16','40 × 40','1,600'],['32','20 × 20','400'],['စုစုပေါင်း','','8,400']])+
        p('သင့် adapter က raw output shape <b>[1, 8400, 85]</b> ကို မျှော်လင့်ထားပါတယ်။ 85 ဆိုတာ box-related values 4 ခု၊ objectness 1 ခုနဲ့ class scores 80 ခုပါ။')+
        box('<b>8,400 ဆိုတာ လူ 8,400 ယောက် တွေ့တာ မဟုတ်ပါဘူး။</b><br>စစ်ဆေးရန် raw candidate locations တွေ ဖြစ်ပါတယ်။ Score filtering နဲ့ NMS လုပ်ပြီးမှ ကျန်တဲ့ boxes ကို သုံးပါတယ်။')+
        p('YOLOX က anchor-free model ဖြစ်ပေမယ့် grid နေရာများနှင့် stride များကို အသုံးပြုနေဆဲပါ။ ဒီ adapter က grid offsets၊ strides နဲ့ exponential size decoding ကို သုံးပြီး box coordinates ပြန်တွက်ပါတယ်။')+
        '<div class="small">SimOTA က YOLOX ကို train လုပ်စဉ် label assignment အတွက် သုံးသောနည်းပါ။ Mosaic/MixUp တို့လည်း training-side techniques ပါ။ ဒီ project ရဲ့ inference run မှာ model ပြန် train မလုပ်သလို SimOTA ကို track ID matching အတွက် မသုံးထားပါ။</div>')

    page('၄။ Score၊ NMS နဲ့ high/low boxes',
        '<h2>လူအတွက် detection score ဘယ်လိုရသလဲ</h2>'+
        formula('person score = objectness × person class score')+
        example('Objectness = 0.80၊ person class score = 0.75 ဆိုရင်<br>person score = 0.80 × 0.75 = 0.60။')+
        p('သင့် adapter က predicted top class ဟာ person ဖြစ်ပြီး person score ≥ 0.10 ရှိတဲ့ candidates ကို ရွေးပါတယ်။ Score 0.60 ကို “လူမှန်ဖြစ်နိုင်ခြေ အတိအကျ 60%” လို့ မယူဆသင့်ပါဘူး။')+
        '<h2>NMS က ဘာလုပ်သလဲ</h2>'+
        p('လူတစ်ယောက်အတွက် box အများကြီး ထွက်လာနိုင်ပါတယ်။ NMS က score မြင့်တဲ့ box ကို အရင်ထားပြီး အလွန်ထပ်နေတဲ့ အခြား boxes ကို ဖြုတ်ပေးပါတယ်။ သင့် detector adapter ရဲ့ NMS IoU threshold က <b>0.50</b> ပါ။')+
        box('NMS က တူနေတဲ့ detection boxes ကို စစ်တာပါ။ နောက် frame ရဲ့ ID ကို ဆက်ချိတ်တဲ့ tracking matching နဲ့ အလုပ်မတူပါဘူး။')+
        table(['Tracking အတွက် အုပ်စု','Score စည်းမျဉ်း','အလုပ်'],[
            ['High-score','≥ 0.60','ပထမအဆင့် matching နဲ့ track အသစ်စခြင်း'],
            ['Low-score','0.10 ≤ score < 0.60','Active confirmed track ကို ဆက်ထိန်းဖို့ အသုံးပြုခြင်း'],
            ['Threshold မပြည့်','Score < သတ်မှတ်ထားသော floor','ဒီ matching အတွက် မသုံးခြင်း']])+
        p('Low-score floor ကို 0.15 သုံးသည့် experiment မှာ score 0.12 box ကို low-stage matching အတွက် ပယ်ပါမယ်။ Floor 0.10 သုံးရင်တော့ score စည်းမျဉ်းကို ဖြတ်နိုင်ပေမယ့် IoU နဲ့ အခြား gates တွေကို ဆက်ဖြတ်ရပါဦးမယ်။')+
        '<div class="small">ကိုးကားချက်: <a href="https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox">OpenCV Zoo YOLOX model</a>၊ <a href="https://arxiv.org/abs/2107.08430">YOLOX paper</a>။ Architecture အယူအဆကို တိုတောင်းစွာ ရှင်းပြထားခြင်းဖြစ်သည်။</div>')

    page('၅။ Kalman Filter က ဘာတွေမှတ်ထားသလဲ',
        p('Kalman Filter က neural network တစ်ခု မဟုတ်ပါဘူး။ အရင်အခြေအနေနဲ့ လက်ရှိ measurement ကို ပေါင်းပြီး state ကို ခန့်မှန်း၊ ပြင်ဆင်ပေးတဲ့ mathematical model ပါ။ Track တစ်ခုချင်းအတွက် filter တစ်ခုစီ ရှိပါတယ်။')+
        formula('x = [cx, cy, w, h, vx, vy, vw, vh]ᵀ')+
        table(['State','အဓိပ္ပာယ်'],[
            ['cx, cy','Box ရဲ့ အလယ်မှတ် x/y coordinates'],
            ['w, h','Box ရဲ့ width နဲ့ height'],
            ['vx, vy','Center x/y တစ် frame အတွင်း ရွေ့နှုန်း'],
            ['vw, vh','Width/height တစ် frame အတွင်း ပြောင်းလဲနှုန်း']])+
        '<h2>YOLO က တိုက်ရိုက်ပေးတာ ၄ ခုပါ</h2>'+
        formula('z = [detected cx, detected cy, detected w, detected h]ᵀ')+
        p('Velocity ၄ ခုကို YOLO က တိုက်ရိုက်မပေးပါဘူး။ Frame များတစ်လျှောက် measurements ရလာတာနဲ့ filter က ပြင်ဆင်ခန့်မှန်းပါတယ်။ Track စစချင်းမှာ velocities ကို 0 နဲ့ စထားပါတယ်။')+
        example('လက်ရှိ state = [100, 100, 40, 100, 5, 0, 0, 0]<br>ဒီ model က 1 frame ကြာရင် center x ကို 100 + 5 = 105 လို့ ခန့်မှန်းမယ်။<br>အခြား velocities က 0 ဖြစ်လို့ center y၊ width နဲ့ height မပြောင်းဘူး။')+
        box('ဒီ code ရဲ့ time step က <b>1 frame</b> ပါ။ vx = 5 ဆိုတာ ဒီ model ထဲမှာ တစ် frame ကို 5 pixels ရွေ့နှုန်းဖြစ်ပြီး၊ တစ် second ကို 5 pixels လို့ မဆိုလိုပါ။')+
        '<div class="small">သင့် model က width w ကို တိုက်ရိုက် state ထဲ ထည့်ထားသည်။ Official tracker အချို့ရဲ့ aspect-ratio state နဲ့ တူတူဟု မယူဆပါနှင့်။ Code: tracker.py → Track.__init__()</div>')

    page('၆။ Predict၊ correct နဲ့ P / Q / R',
        table(['အဆင့် / symbol','လွယ်လွယ်ပြောရရင်'],[
            ['Predict','အရင် state ကနေ ဒီ frame ရဲ့ state ကို ခန့်မှန်းတယ်။'],
            ['Correct','Box ကို match လုပ်ပြီးရင် measurement အသစ်နဲ့ state ကို ပြင်တယ်။'],
            ['P','State ခန့်မှန်းချက် ဘယ်လောက် မသေချာသလဲကို မှတ်တယ်။'],
            ['Q','Motion model ကိုယ်တိုင် လွဲနိုင်မှုအတွက် ထည့်ထားတဲ့ noise covariance။'],
            ['R','Detection measurement လွဲနိုင်မှုအတွက် ထည့်ထားတဲ့ noise covariance။']])+
        formula('xpre = A xprevious<br>Ppre = A Pprevious Aᵀ + Q<br>K = Ppre Hᵀ (H Ppre Hᵀ + R)⁻¹<br>xpost = xpre + K (z − H xpre)')+
        p('A က state ကို နောက် frame သို့ ရွှေ့တွက်ပေးတယ်။ H က state ထဲက measurement နဲ့ သက်ဆိုင်တဲ့ ပထမ 4 components ကို ရွေးပေးတယ်။ K ကို Kalman gain လို့ ခေါ်ပါတယ်။')+
        example('Center x တစ်ခုတည်းကို ဥပမာကြည့်မယ်။<br>Prediction = 105၊ detection = 115၊ Ppre = 36၊ R = 25။<br>K = 36 ÷ (36 + 25) = 0.590။<br>Corrected center = 105 + 0.590 × (115 − 105) ≈ 110.90။')+
        box('ဒီ scalar ဥပမာက detector နဲ့ prediction ကို ဘယ်လိုပေါင်းသလဲ ရှင်းပြတာပါ။ တကယ့် code က 8-state / 4-measurement matrices နဲ့ တွက်ပါတယ်။')+
        '<div class="small">သင့် code မှာ initial P ၏ position/size std = 0.10h၊ velocity std = 0.0625h ဖြစ်သည်။ Q ၏ position/size std = 0.05h၊ velocity std = 0.00625h ဖြစ်သည်။ R ၏ measurement std = 0.05h ဖြစ်သည်။ Covariance ထဲမှာ std မဟုတ်ဘဲ std² ကို ထည့်သည်။ ဒီ coefficients တွေက model assumptions ဖြစ်ပြီး measured accuracy မဟုတ်ပါ။</div>')

    page('၇။ Measurement-noise scale<br>နဲ့ normalize လုပ်ပုံ',
        p('Prediction step မတိုင်မီ track ထဲက box height ကို h လို့ ခေါ်မယ်။ သင့် code မှာ measurement standard deviation ကို box height ရဲ့ 5% နဲ့ သတ်မှတ်ထားပါတယ်။')+
        formula('σR = 0.05 × h<br>R = diag(σR², σR², σR², σR²)<br>dE² = (Δx² + Δy²) / σR²')+
        p('Normalize လုပ်တာက pixel distance ကို ဒီ scale နဲ့ စားလိုက်တာပါ။ “ဘယ်လောက် pixels ဝေးသလဲ” ကနေ “ဒီ box scale နဲ့ယှဉ်ရင် ဘယ်လောက်ဝေးသလဲ” ဆိုတာကို ပြောင်းကြည့်တာပါ။')+
        table(['Height h','σR','10 pixels ÷ σR','dE²','Gate 5.991'],[
            ['50 pixels','2.5','4 units','16','ပယ်'],
            ['100 pixels','5','2 units','4','ဖြတ်နိုင်'],
            ['200 pixels','10','1 unit','1','ဖြတ်နိုင်']])+
        example('Box height 100 ဆိုရင် σR = 5 pixels။<br>Center ကွာခြားချက်က (10, 0) ဖြစ်ရင်<br>dE² = (10² + 0²) ÷ 5² = 100 ÷ 25 = 4။<br>4 ≤ 5.991 ဖြစ်လို့ ဒီ motion gate ကို ဖြတ်နိုင်တယ်။')+
        '<h2>ဒါကြောင့် fixed pixel radius မဟုတ်ပါ</h2>'+
        table(['Height','ဒီ Euclidean gate ရဲ့ pixel radius ခန့်မှန်းတန်ဖိုး'],[
            ['50','6.12 pixels'],['100','12.24 pixels'],['200','24.48 pixels']])+
        box('ဒီ control က <b>R</b> ကို သုံးထားပေမယ့် prediction uncertainty <b>P</b> ကို မထည့်ထားပါ။ YOLO score 0.60 နဲ့ σR = 5 pixels က အဓိပ္ပာယ်နဲ့ unit မတူပါဘူး။ Gate ဖြတ်နိုင်တာတစ်ခုတည်းနဲ့ ID matching ရမယ်လို့လည်း မဆိုလိုပါ။'))

    circle='''<svg viewBox="0 0 640 190" aria-label="Measurement နှင့် prediction uncertainty gate ဥပမာ">
      <rect width="640" height="190" rx="12" fill="#eff6f8"/>
      <circle cx="200" cy="96" r="77" fill="#e0f2ed" stroke="#16867c" stroke-width="3"/>
      <circle cx="200" cy="96" r="49" fill="none" stroke="#d79d31" stroke-width="3" stroke-dasharray="7 5"/>
      <path d="M190 96h20 M200 86v20" stroke="#244b61" stroke-width="4"/>
      <circle cx="260" cy="96" r="6" fill="#be526c"/>
      <text x="345" y="49" font-family="ModelMyanmar" font-size="15" fill="#244b61">ခန့်မှန်းရာနေရာ = +</text>
      <text x="345" y="89" font-family="ModelMyanmar" font-size="15" fill="#be526c">တွေ့ရာနေရာ = အနီစက်</text>
      <text x="345" y="129" font-family="ModelMyanmar" font-size="14" fill="#947021">အဝါ = R သာ ထည့်တွက်</text>
      <text x="345" y="165" font-family="ModelMyanmar" font-size="14" fill="#14776d">အစိမ်း = P + R ထည့်တွက်</text>
    </svg>'''
    page('၈။ Mahalanobis က uncertainty ကို ဘယ်လိုထည့်သလဲ',
        p('Detection center နဲ့ predicted center ကြား residual ကို r လို့ ခေါ်ပါတယ်။ Mahalanobis က ဒီ residual ကို innovation covariance S နဲ့ ယှဉ်စစ်ပါတယ်။')+
        formula('r = detected center − predicted center<br>S = Hposition Ppre Hpositionᵀ + Rposition<br>dM² = rᵀ S⁻¹ r')+
        example('ဥပမာ center x/y နှစ်ခုလုံးအတွက် Ppre variance = 36၊ R variance = 25 ဆိုပါစို့။ S variance = 61 ဖြစ်မယ်။<br>Center residual = (15, 0) ဆိုရင်<br>Euclidean dE² = 225 ÷ 25 = 9 → ပယ်။<br>Mahalanobis dM² = 225 ÷ 61 ≈ 3.689 → ဖြတ်နိုင်။')+
        circle+
        p('ဒီဥပမာမှာ R-only gate ရဲ့ radius က 12.24 pixels ခန့်၊ P + R gate က 19.12 pixels ခန့် ဖြစ်ပါတယ်။ Prediction မသေချာမှုကို ထည့်စဉ်းစားလို့ ပိုကျယ်တဲ့နေရာကို လက်ခံနိုင်တာပါ။')+
        box('Cutoff 5.991 ကို center coordinates 2 ခုအတွက် χ² 95% model cutoff အဖြစ် သုံးထားပါတယ်။ “ဒီ observation က အမှန်ဖြစ်နိုင်ခြေ 95%” လို့ ပြောတာ မဟုတ်ပါ။')+
        '<div class="small">သင့် current model ရဲ့ logged center covariance က isotropic ဖြစ်လို့ ဒီနေရာမှာ circular gate ပေါ်လာသည်။ General Mahalanobis gate က covariance ပေါ်မူတည်ပြီး ellipse ဖြစ်နိုင်သည်။ ဒီ diagram သည် ရှင်းလင်းရေးဥပမာသာ ဖြစ်သည်။</div>')

    page('၉။ IoU နဲ့ Hungarian matching ဘယ်လိုဆက်သလဲ',
        '<h2>IoU = box နှစ်ခု ဘယ်လောက်ထပ်သလဲ</h2>'+
        formula('IoU = ထပ်နေသော ဧရိယာ ÷ စုစုပေါင်းပေါင်းထားသော ဧရိယာ')+
        example('Predicted box = [85, 50, 125, 150]<br>Detected box = [95, 50, 135, 150]<br>ထပ်နေသော ဧရိယာ = 30 × 100 = 3,000။<br>Union = 4,000 + 4,000 − 3,000 = 5,000။<br>IoU = 3,000 ÷ 5,000 = 0.60။')+
        p('Low-score stage ရဲ့ IoU gate က 0.50 ဖြစ်လို့ အပေါ်က box pair ဟာ IoU စည်းမျဉ်းကို ဖြတ်နိုင်ပါတယ်။ ဒါပေမယ့် score floor နဲ့ optional motion gate ကိုလည်း ဖြတ်ရပါဦးမယ်။')+
        '<h2>လူနဲ့ box များလာရင် တစ်ခုချင်းစီ လောဘတကြီး မရွေးပါ</h2>'+
        table(['ရှင်းလင်းရေး score table','Detection 1','Detection 2'],[
            ['Track 1','0.60','0.55'],['Track 2','0.58','0.49 → gate မဖြတ်']])+
        p('Track 1 ကို Detection 1 နဲ့ အရင်ချိတ်လိုက်ရင် Track 2 အတွက် 0.49 pair ပဲကျန်ပြီး low IoU gate မဖြတ်နိုင်တော့ပါဘူး။')+
        box('ဒီ assignment algorithm က <b>ခွင့်ပြုထားသော pairs အများဆုံး ချိတ်နိုင်အောင် အရင်ရွေး</b> ပြီး၊ အဲဒီအထဲက IoU sum ပိုကောင်းတာကို ရွေးပါတယ်။ ဥပမာမှာ Track 1 → Detection 2၊ Track 2 → Detection 1 လုပ်ရင် နှစ်ခုလုံး ချိတ်နိုင်ပါတယ်။')+
        p('Hungarian solver က same frame ထဲမှာ detection တစ်ခုကို track နှစ်ခုက မယူမိစေဘဲ၊ ခွင့်ပြုထားတဲ့ choices တွေထဲက global assignment ကို ရွေးပေးတာပါ။ လူရဲ့ အမှန်တကယ် identity ကို သိထားပြီး ရွေးတာ မဟုတ်ပါဘူး။')+
        '<div class="small">အထက်က matrix သည် solver အယူအဆအတွက် toy scores ဖြစ်သည်။ Real-frame metric table မဟုတ်ပါ။</div>')

    page('၁၀။ ID ဘယ်အချိန်စမလဲ၊ ဘယ်အချိန်ပျောက်မလဲ',
        table(['Track state','သင့် core implementation မှာ'],[
            ['Tentative','Unmatched high-score box ကနေ စတင်တယ်။ နောက် frame high-score match ရမှ confirm ဖြစ်တယ်။'],
            ['Active confirmed','Confirmed ဖြစ်ပြီး အရင် frame မှာ မြင်ထားတာ။ Low-score matching လုပ်ခွင့်ရှိတယ်။'],
            ['Lost / retained','မကြာသေးခင် frame တစ်ခုမှာ လွတ်ထားပေမယ့် buffer ထဲမှာ ထိန်းထားတယ်။ High-score box နဲ့ ပြန်ချိတ်နိုင်တယ်။'],
            ['Removed','Buffer သက်တမ်းကျော်ရင် track ကို ဖယ်တယ်။']])+
        p('Buffer ကို source FPS နဲ့ညီအောင် 1 second အဖြစ် သတ်မှတ်ထားပါတယ်။ ဥပမာ 25 FPS video အတွက် buffer 25 frames ပါ။ Track ထိန်းထားတာနဲ့ output box ပြနေတာ အဓိပ္ပာယ်မတူပါဘူး။')+
        '<h2>Low-score observation တစ်ခုပယ်မိရင်</h2>'+
        table(['Frame','Constructed toy test'],[
            ['1-2','High-score boxes နဲ့ ID 1 ကို confirm လုပ်ထားတယ်။'],
            ['3','Euclidean gate က low-score box ကို ပယ်တယ်။'],
            ['4-5','အရင် frame မှာ မမြင်ထားတော့လို့ low-stage အတွက် eligible မဖြစ်တော့ဘူး။'],
            ['6','High-score box ရလာပြီး ID 1 ကို ပြန်ချိတ်နိုင်တယ်။']])+
        box('Low-score matching က previous-frame active track ကိုသာ စဉ်းစားတဲ့အတွက် rejection တစ်ကြိမ်က နောက် observations တွေကိုပါ ဆက်လွတ်စေနိုင်ပါတယ်။ ဒါကို toy test နဲ့ အတည်ပြုထားပေမယ့် real FN အားလုံးရဲ့ အကြောင်းရင်းဟု မဆိုလိုပါ။')+
        '<h2>Adaptive confidence floor</h2>'+
        p('နောက်ဆုံး high-score match ကနေ 2 frames ထက် မကျော်သေးရင် 0.10 သုံးတယ်။ 3 frames နဲ့အထက်ဆိုရင် 0.15 သုံးတယ်။ ဥပမာ score 0.12 box က 0.10 floor ကို ဖြတ်နိုင်ပေမယ့် 0.15 floor ကို မဖြတ်နိုင်ပါဘူး။')+
        '<div class="small">ဒီ professor-aligned study မှာ low-score birth၊ extra low-gap recovery နဲ့ appearance မထည့်ထားပါ။ အရင်စမ်းထားသော full_priority3 နည်းနှင့် lifecycle settings မတူပါ။</div>')

    results=list(csv.DictReader((ROOT/'combined_metrics.csv').open()))
    bykey={(r['benchmark'],r['variant']):r for r in results}
    result_rows=[]
    for dataset in ('MOT17','MOT20'):
        for mode,label in (('iou010','IoU .10'),('euclidean010','Euclidean .10'),('mahalanobis010','Mahalanobis .10')):
            r=bykey[dataset,mode]
            result_rows.append([dataset+' / '+label,f'{int(r["FP"]):,}',f'{int(r["FN"]):,}',f'{float(r["IDF1"]):.2f}',f'{float(r["HOTA"]):.2f}'])
    page('၁၁။ ဒီ model နဲ့ စမ်းကြည့်တော့ ဘာတွေ့သလဲ',
        p('Professor feedback အတိုင်း confidence floor 0.10၊ 0.15၊ adaptive နဲ့ Euclidean/Mahalanobis gates ကို ခွဲစမ်းထားပါတယ်။ စုစုပေါင်း 6 settings၊ 11 scenes၊ 14,247 frames ပါ။ အောက်ကဇယားက motion comparison အတွက် floor 0.10 တူတူရဲ့ combined results ပါ။')+
        table(['ဒေတာ / နည်း','FP ↓','FN ↓','IDF1 ↑','HOTA ↑'],result_rows)+
        ul(['FP နဲ့ FN က နည်းလေကောင်းလေ၊ IDF1 နဲ့ HOTA က များလေကောင်းလေ ဖြစ်ပါတယ်။',
            'Euclidean gate က FP လျော့သော်လည်း FN တိုးပြီး IDF1/HOTA ကျသွားပါတယ်။',
            'Mahalanobis က useful observations တွေကို Euclidean ထက် ပိုထိန်းပေးပေမယ့် ဒီ setting မှာ baseline scores ကို မမီပါဘူး။',
            'Fixed 0.15 က MOT17 IDF1/HOTA ပိုကောင်းပေမယ့် MOT20 မှာ fixed 0.10 က ပိုကောင်းပါတယ်။'])+
        box('အဓိကသင်ခန်းစာက <b>uncertainty ထည့်လိုက်ရုံ၊ threshold တင်းကျပ်လိုက်ရုံနဲ့ tracking အားလုံး ပိုကောင်းမလာနိုင်ဘူး</b> ဆိုတာပါ။ Useful observations ပယ်မိမှုနဲ့ track lifecycle ကိုပါ တွဲစစ်ရပါတယ်။')+
        '<div class="small">ဒီရလဒ်တွေက previously inspected development data ပေါ်က ရလဒ်များဖြစ်သည်။ Statistical significance သို့မဟုတ် unseen-data generalization မပြထားပါ။ IDF1 သည် audited evaluator မှ ရလဒ်ဖြစ်သည်။ Full six-setting tables ကို အသေးစိတ် report / combined_metrics.csv တွင် ဖတ်နိုင်သည်။</div>'+
        '<div class="sources small"><b>မူရင်းနည်းပညာရင်းမြစ်များ</b><br><a href="https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox">OpenCV Zoo YOLOX-S</a> · <a href="https://arxiv.org/abs/2107.08430">YOLOX paper</a><br><a href="https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_pafpn.py">YOLOX backbone / neck code</a> · <a href="https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/models/yolo_head.py">YOLOX head code</a><br><a href="https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html">OpenCV KalmanFilter</a> · <a href="https://github.com/nwojke/deep_sort/blob/master/deep_sort/kalman_filter.py">Position-only chi-square gating reference</a></div>')

    page('၁၂။ Frame တစ်ခုကို အစအဆုံး တွက်ကြည့်မယ်',
        p('အောက်က values တွေက system အလုပ်လုပ်ပုံကို ရှင်းပြဖို့ သတ်မှတ်ထားသော <b>illustrative example</b> ပါ။ Real experiment မှ ဖမ်းယူထားတဲ့ frame မဟုတ်ပါ။ ID 7 က အရင် frame မှာ active confirmed ဖြစ်ထားတယ်လို့ ယူဆမယ်။')+
        table(['အဆင့်','တွက်ချက်မှု / ဆုံးဖြတ်ချက်'],[
            ['1. Previous state','cx = 100၊ cy = 100၊ w = 40၊ h = 100၊ vx = 5။ အခြား velocities = 0။'],
            ['2. Predict','နောက် center = (105, 100)။ Predicted box = [85, 50, 125, 150]။'],
            ['3. Detection','YOLO box = [95, 50, 135, 150] → center (115, 100)။ Score = 0.50 × 0.40 = 0.20။'],
            ['4. Score / IoU','0.20 က low score အုပ်စုဝင်ပြီး floor 0.10/0.15 ကို ဖြတ်တယ်။ IoU = 0.60 ≥ 0.50။'],
            ['5. Euclidean gate','h = 100 → σR = 5 → R variance = 25။ Residual = (10, 0)။ dE² = 100/25 = 4 ≤ 5.991။'],
            ['6. Mahalanobis','Ppre center variance = 36 လို့ ယူဆလျှင် S = 36 + 25 = 61။ dM² = 100/61 ≈ 1.639 ≤ 5.991။'],
            ['7. Assignment','အခြား competing tracks မရှိဘူးလို့ ယူဆထားလို့ ဒီ detection ကို ID 7 နဲ့ ချိတ်မယ်။'],
            ['8. Correct state','Center x အတွက် K = 36/61 ≈ 0.590။ Updated cx = 105 + 0.590 × 10 ≈ 110.90။'],
            ['9. Output','Detection box ကို ID 7 နဲ့ output ပြမယ်။ Kalman state ကို နောက် frame prediction အတွက် သိမ်းထားမယ်။']])+
        box('<b>ဒီ code မှာ ဘယ် box ကို ပုံပေါ်ဆွဲသလဲ</b><br>Output က match ရထားတဲ့ detection box ဖြစ်ပါတယ်။ Kalman-corrected box ကို တိုက်ရိုက်ဆွဲတာ မဟုတ်ပါဘူး။ Corrected state က နောက် prediction နဲ့ matching အတွက် အသုံးဝင်တာပါ။')+
        '<h2>Professor ကို တိုတိုရှင်းပြရန်</h2>'+
        p('“ကျွန်မက pretrained YOLOX-S နဲ့ လူကို detect လုပ်ပြီး၊ ကိုယ်ပိုင် OpenCV Kalman / IoU association code နဲ့ ID ဆက်ထိန်းထားပါတယ်။ Measurement-noise-normalized Euclidean နဲ့ prediction uncertainty ပါတဲ့ Mahalanobis gate ကို ခွဲစမ်းပြီး၊ useful observations ပယ်မိခြင်းကြောင့် overall performance ကျနိုင်ကြောင်း စစ်ထားပါတယ်။”')+
        '<div class="small">ဒီ guide ရဲ့ အကြောင်းအရာကို code ထဲက demo.py၊ tracker.py နှင့် professor_aligned_study/tracker_variant.py ပေါ် အခြေခံထားသည်။ Pretrained detector ကို ဒီ experiment မှာ မပြန်လေ့ကျင့်ထားပါ။</div>')

    assert len(pages)==TOTAL
    css=''.join(fonts)+'''*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#203b4b;font-family:ModelMyanmar,sans-serif;font-size:10.7pt;line-height:1.78}.page{width:210mm;min-height:297mm;padding:15mm 17mm 18mm;margin:8mm auto;background:white;position:relative}header{font-size:8pt;color:#6a828c;border-bottom:1px solid #cfdce2;padding-bottom:3mm;margin-bottom:5mm}h1{font-size:17pt;line-height:1.55;color:#195666;margin:0 0 4mm}h2{font-size:12pt;line-height:1.65;color:#168378;margin:4mm 0 2mm}p{margin:2mm 0 2.5mm}.note{background:#eaf6f2;border-left:3px solid #16867b;padding:3mm 4mm;margin:3mm 0;break-inside:avoid}.example{background:#f4f6fb;border-left:3px solid #6178a5;padding:3mm 4mm;margin:3mm 0;break-inside:avoid}.formula{font-family:Arial,ModelMyanmar,sans-serif;font-size:11pt;line-height:1.75;background:#f0f5f8;padding:3mm 4mm;margin:3mm 0;border-radius:2mm}table{border-collapse:collapse;width:100%;font-size:9.4pt;line-height:1.7;margin:3mm 0;break-inside:avoid}th{background:#24586a;color:white;text-align:left;padding:2mm}td{padding:1.8mm 2mm;border-bottom:1px solid #d4e0e5;vertical-align:top}tr:nth-child(even){background:#f3f7f9}ul{padding-left:5mm;margin:2mm 0}li{padding-left:1mm;margin:2mm 0}.small{font-size:8.5pt;line-height:1.7;color:#59717c}.flow{text-align:center;padding:2mm;margin:2mm 0}.flow div{background:#24586a;color:white;border-radius:2mm;padding:2mm 3mm}.flow span{display:block;color:#168378;line-height:1.3}.resize{display:flex;gap:2mm;align-items:center;margin:4mm 0}.resize div{flex:1;text-align:center;background:#edf5f6;padding:3mm 1mm;border-radius:2mm}.resize span{color:#168378}svg{display:block;width:100%;margin:3mm 0}a{color:#13776d}.sources{margin-top:3mm}footer{position:absolute;bottom:8mm;left:17mm;right:17mm;display:flex;justify-content:space-between;border-top:1px solid #cfdce2;padding-top:2mm;color:#6a828c;font-size:7.5pt}@page{size:A4;margin:0}@media print{body{background:white}.page{margin:0;break-after:page}.page:last-child{break-after:auto}}'''
    doc='<!doctype html><html lang="my"><meta charset="utf-8"><title>ByteTrack Model - အသေးစိတ် အလွယ်လမ်းညွှန်</title><style>'+css+'</style><body>'+''.join(pages)+'</body></html>'
    html_path=ROOT/'model_detailed_easy_burmese.html';html_path.write_text(doc)
    class Text(HTMLParser):
        def __init__(self):super().__init__();self.output=[]
        def handle_starttag(self,tag,attrs):
            if tag in ('p','h1','h2','div','li','tr','section','header','footer'):self.output.append('\n')
            if tag in ('td','th'):self.output.append(' | ')
            if tag=='br':self.output.append('\n')
        def handle_data(self,text):self.output.append(text)
    parser=Text();parser.feed(''.join(pages));(ROOT/'model_detailed_easy_burmese.txt').write_text(''.join(parser.output).strip()+'\n')
    print(json.dumps(dict(pages=TOTAL,html=str(html_path),pdf=str(WORKSPACE/'output/pdf/ByteTrack_Model_Detailed_Easy_Burmese.pdf'))))


if __name__=='__main__':main()
