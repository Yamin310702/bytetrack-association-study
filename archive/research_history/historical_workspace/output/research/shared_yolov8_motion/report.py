"""Produce a self-contained Burmese explanation with measured evidence."""
import base64
import csv
import html
import io
import json
from pathlib import Path
from model import HERE, DETECTOR
from data import digest


def main():
    out = HERE / 'results'
    smoke = json.loads((out / 'smoke_v1/checks.json').read_text())
    joint = json.loads((out / 'joint_pilot_v1/summary.json').read_text())
    frozen = json.loads((out / 'frozen_pilot_v1/summary.json').read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    labels = ['Backbone', 'Neck', 'Detection head', 'Motion MLP']
    keys = ['backbone', 'neck', 'detection_head', 'motion_head']
    x = np.arange(4)
    for shift, kind, color in [(-.18, 'detection_only', '#6857cd'), (.18, 'motion_only', '#119c8d')]:
        values = [smoke['gradient_norms'][kind][k] for k in keys]
        axes[0].bar(x + shift, [max(v, 1e-5) for v in values], .35,
                    label=kind.replace('_', ' '), color=color)
        for xx, v in zip(x + shift, values):
            if v == 0:
                axes[0].text(xx, .00002, '0', ha='center', fontsize=10)
    axes[0].set_yscale('log')
    axes[0].set_ylim(1e-5, 250)
    axes[0].set_xticks(x, labels, rotation=12)
    axes[0].set_title('Separate losses reach shared YOLO layers')
    axes[0].set_ylabel('Gradient L2 norm (log scale; 0 labelled)')
    axes[0].legend(fontsize=8)
    vals = [joint['initial_validation']['zero_displacement_RMSE'],
            frozen['best_validation_normalized_endpoint_RMSE'],
            joint['best_validation_normalized_endpoint_RMSE']]
    bars = axes[1].bar(['Zero displacement', 'Frozen YOLO + MLP', 'Shared joint model'], vals,
                       color=['#b4bec8', '#6857cd', '#119c8d'])
    axes[1].bar_label(bars, fmt='%.4f', padding=3)
    axes[1].set_ylim(0, .07)
    axes[1].tick_params(axis='x', labelsize=8)
    axes[1].set_ylabel('Normalized endpoint RMSE (lower is better)')
    axes[1].set_title('Tiny validation pilot: no improvement established')
    fig.suptitle('Working backpropagation does not yet prove better tracking', fontsize=15)
    chart = out / 'gradient_and_pilot.png'
    fig.savefig(chart, dpi=170, facecolor='white')
    plt.close(fig)
    b64 = base64.b64encode(chart.read_bytes()).decode()
    arch = '''<svg viewBox="0 0 1000 520" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Shared YOLO detection and motion architecture">
    <defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#455468"/></marker></defs>
    <g font-family="Arial,sans-serif" text-anchor="middle" font-size="21">
    <rect x="230" y="15" width="540" height="55" rx="15" fill="#eff1f8"/><text x="500" y="50">Previous frame + Current frame</text>
    <rect x="150" y="110" width="700" height="85" rx="16" fill="#e4defb"/><text x="500" y="145">Shared YOLOv8n Backbone + Neck</text><text x="500" y="175" font-size="17">Motion loss can update these shared weights</text>
    <rect x="45" y="240" width="400" height="95" rx="15" fill="#e4defb"/><text x="245" y="275">YOLO Detection Head</text><text x="245" y="308" font-size="17">Boxes + class scores → L_det</text>
    <rect x="555" y="240" width="400" height="95" rx="15" fill="#ccefe8"/><text x="755" y="275">Our Motion MLP</text><text x="755" y="308" font-size="17">P3 regions + geometry → L_motion</text>
    <rect x="150" y="385" width="700" height="55" rx="14" fill="#eff1f8"/><text x="500" y="420">Kalman + association: later inference integration</text>
    <text x="500" y="493" fill="#6857cd">Training: L = L_det + λ L_motion → backward() → step()</text>
    </g><g fill="none" stroke="#455468" stroke-width="2.5" marker-end="url(#a)"><path d="M500 70V108"/><path d="M500 195V217H245V238"/><path d="M500 195V217H755V238"/><path d="M245 335V360H500V382"/><path d="M755 335V360H500"/></g></svg>'''
    doc = f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Shared YOLO + Motion MLP — မြန်မာရှင်းလင်းချက်</title><style>
    body{{margin:0;background:#f2f5f9;color:#243246;font:17px/1.95 "Myanmar Text","Noto Sans Myanmar",sans-serif}}
    main{{max-width:1080px;margin:auto;padding:35px 24px}}section{{background:white;border-radius:18px;padding:26px 32px;margin:22px 0;box-shadow:0 3px 18px #25365008}}
    h1{{font-size:30px;line-height:1.5}}h2{{font-size:23px;color:#5544a8}}.tag{{color:#087e73;font-weight:700}}.note{{border-left:5px solid #e7b64c;padding:12px 20px;background:#fffaed}}table{{border-collapse:collapse;width:100%;font-size:16px}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #e5eaf1}}th{{background:#f3f0fc}}code{{background:#edf1f8;padding:3px 6px}}img,svg{{width:100%;height:auto}}a{{color:#5544a8}}.eq{{background:#edf7f5;padding:16px 22px;border-radius:12px;font-family:monospace;font-size:18px}}small{{color:#5d6c7b}}@media print{{section{{break-inside:avoid;box-shadow:none}}body{{background:white}}main{{padding:0}}}}
    </style><main><span class="tag">2026-12-01 · Implementation + backpropagation audit</span>
    <h1>ဆရာပြောသည့် Shared YOLO + Motion Model ကို စတင်တည်ဆောက်ခြင်း</h1>
    <p>အဓိကအပြောင်းအလဲက <b>YOLO ထုတ်ပေးသည့် feature maps ကို detection နှင့် motion prediction နှစ်ခုလုံး မျှသုံးခြင်း</b> ဖြစ်ပါတယ်။ Motion prediction မှားတဲ့အခါ MLP အပြင် YOLO shared layers ကိုပါ backpropagation ဖြင့် ပြင်နိုင်ပါတယ်။</p>
    <section><h2>၁။ အရင် model နဲ့ ဘာကွာသလဲ?</h2>
    <table><tr><th>အရင် association MLP</th><th>ဒီ prototype အသစ်</th></tr><tr><td>Frozen YOLO detections + frozen OSNet appearance + matching features</td><td>Previous/current ပုံနှစ်ပုံမှ shared YOLO neck features</td></tr><tr><td>ဘယ် candidate နဲ့ ချိတ်မလဲ၊ မချိတ်ဘဲထားမလား ဆိုတာ သင်ယူခြင်း</td><td>အရင်ပုံမှ ယခုပုံအထိ လူရဲ့ center ဘယ်လောက်ရွေ့သလဲ သင်ယူခြင်း</td></tr><tr><td>အသေးစား MLP ကိုပဲ train လုပ်ခဲ့ခြင်း</td><td>Motion MLP နှင့် YOLO shared weights ကို train လုပ်နိုင်ခြင်း</td></tr></table>
    <p>အရင် MLP မှာလည်း backpropagation သုံးပြီးသားပါ။ အသစ်က <b>motion loss ရဲ့ gradient ကို shared YOLO ဆီပါ ပြန်ပို့နိုင်ခြင်း</b> ဖြစ်ပါတယ်။ ဒီ model မှာ OSNet မသုံးထားပါဘူး။</p>{arch}</section>
    <section><h2>၂။ ပုံနှစ်ပုံကနေ motion ကို ဘယ်လိုတွက်သလဲ?</h2>
    <ol><li>Previous/current ပုံနှစ်ပုံကို တူညီသော YOLO ဖြင့် feature maps ထုတ်ပါတယ်။ Smoke/pilot မှာ 320×320၊ trainer default က 640×640 ဖြစ်ပါတယ်။</li>
    <li>အရင် frame ရဲ့ လူ box ပတ်ဝန်းကျင်ကို နှစ်ဆချဲ့ပြီး search region သတ်မှတ်ပါတယ်။ အဲဒီနေရာကို ပုံနှစ်ပုံလုံးရဲ့ P3 feature မှာ 3×3 grid ဖြင့် sample လုပ်ပါတယ်။ <b>ယခုပုံရဲ့ GT box ကို region ရွေးဖို့ မသုံးပါဘူး။</b></li>
    <li>အရင် feature၊ ယခု feature၊ feature ကွာခြားချက်၊ အရင် box ရဲ့ center/size နှင့် အချိန်ကွာခြားချက်ကို MLP ထဲ ထည့်ပါတယ်။</li>
    <li><code>1733 → 128 ReLU → 64 ReLU → 2 Linear</code> ဖြစ်ပြီး parameter <b>230,338</b> ခုရှိပါတယ်။ Output နှစ်ခုက ဘယ်/ညာ၊ အပေါ်/အောက် ရွေ့လျားပမာဏ ဖြစ်ပါတယ်။ အနုတ်တန်ဖိုးလိုအပ်လို့ output မှာ sigmoid မသုံးပါဘူး။</li></ol>
    <div class="eq">d = (current center − previous center) / previous box size<br>velocity = d / elapsed seconds</div>
    <p>ဥပမာ လူ box အကျယ် 50 pixels ရှိပြီး ညာဘက် 10 pixels ရွေ့ရင် dx = 10/50 = 0.2 ဖြစ်ပါတယ်။ အချိန် 0.1 seconds ကြာရင် velocity က 100 pixels/second ဖြစ်ပါတယ်။ Velocity ကို displacement ကနေ ပြန်တွက်ထားတာပါ။ လွတ်လပ်တဲ့ velocity head မထည့်ထားပါဘူး။</p>
    <p class="note">ဒါက မြင်ပြီးသား previous/current frame နှစ်ပုံအကြား motion ကို ခန့်မှန်းတာပါ။ အနာဂတ် frame ကို ကြိုမြင်နိုင်တာ၊ လူရဲ့ ID ကို တိုက်ရိုက်သိတာ မဟုတ်ပါဘူး။</p></section>
    <section><h2>၃။ Backpropagation အလုပ်လုပ်ပုံ</h2><div class="eq">L_total = L_detection + λ × L_motion<br>loss.backward() → gradients<br>optimizer.step() → weights update</div>
    <p>GT box နဲ့ ခန့်မှန်းထားတဲ့ detection ကို နှိုင်းပြီး detection loss တွက်ပါတယ်။ ခန့်မှန်းထားတဲ့ displacement နဲ့ GT displacement ကို နှိုင်းပြီး Smooth L1 motion loss တွက်ပါတယ်။ ဒီ loss နှစ်ခုကို ပေါင်းပြီး weights ပြင်ပါတယ်။</p>
    <table><tr><th>Loss</th><th>ပြင်နိုင်သည့် modules</th></tr><tr><td>Detection loss</td><td>Detection head + Backbone + Neck</td></tr><tr><td>Motion loss</td><td>Motion MLP + Backbone + Neck</td></tr></table>
    <p>Kalman Filter၊ NMS နှင့် Hungarian matching ကတော့ ဒီ training graph အပြင်မှာ ရှိပါတယ်။ အဲဒီအပိုင်းတွေကိုပါ gradient ဖြတ်သွားတယ်လို့ မဆိုလိုပါဘူး။</p></section>
    <section><h2>၄။ တကယ်စမ်းပြီး အတည်ပြုထားသည့် အချက်များ</h2>
    <p>MOT17-05 ရဲ့ frame 20/21၊ လူ transition 4 ခုကို သုံးပြီး optimizer 8 steps စမ်းခဲ့ပါတယ်။</p>
    <ul><li>Motion loss မှ Backbone gradient = <b>{smoke['gradient_norms']['motion_only']['backbone']:.6f}</b>၊ Neck gradient = <b>{smoke['gradient_norms']['motion_only']['neck']:.6f}</b> ရခဲ့ပါတယ်။ သုညမဟုတ်လို့ shared layers ဆီ gradient ရောက်ကြောင်း ပြပါတယ်။</li>
    <li>YOLO ကို freeze လုပ်တဲ့ control မှာ shared-layer gradient = 0 ဖြစ်ပြီး MLP gradient ကတော့ ရှိနေပါတယ်။</li>
    <li>Backbone၊ Neck၊ Detection head၊ Motion head ရဲ့ weights လေးအုပ်စုလုံး optimizer ပြီးနောက် ပြောင်းခဲ့ပါတယ်။</li>
    <li>Geometry၊ temporal units နှင့် frame indexing test သုံးခုလုံး အောင်မြင်ပါတယ်။</li></ul>
    <p>Single-pair training motion loss က <b>{smoke['initial']['motion_loss']:.8f} → {smoke['final']['motion_loss']:.8f}</b> ဖြစ်ပါတယ်။ တူညီတဲ့ pair ကို ထပ်လေ့ကျင့်ထားလို့ ဒီတန်ဖိုးကို test performance လို့ မယူရပါဘူး။</p>
    <img src="data:image/png;base64,{b64}" alt="Measured gradient norms and tiny pilot validation errors"></section>
    <section><h2>၅။ Scene ခွဲထားတဲ့ pilot ရလဒ်</h2>
    <p>Train: MOT17-05 မှ pair 4 ခု၊ object transition 10 ခု။ Validation: MOT17-09 မှ pair 2 ခု၊ transition 11 ခု။ Seed တူ၊ 3 epochs၊ 320×320 ဖြင့် စမ်းထားပါတယ်။ အောက်ပါ error က previous box size ဖြင့် normalize လုပ်ထားသော endpoint RMSE ဖြစ်ပြီး <b>နည်းလေကောင်းလေ</b> ဖြစ်ပါတယ်။</p>
    <table><tr><th>Model</th><th>Validation error</th></tr><tr><td>လုံးဝမရွေ့ဘူးလို့ ခန့်မှန်းခြင်း</td><td>{vals[0]:.5f}</td></tr><tr><td>YOLO frozen + Motion MLP</td><td>{vals[1]:.5f}</td></tr><tr><td>Shared YOLO + Motion MLP</td><td>{vals[2]:.5f}</td></tr></table>
    <p class="note"><b>လက်ရှိ pilot မှာ shared model က ရိုးရှင်းတဲ့ zero-motion baseline ကို မကျော်သေးပါဘူး။</b> Validation နဲ့ epoch ရွေးထားတဲ့ ရလဒ်ဖြစ်ပြီး independent test မဟုတ်ပါဘူး။ Tracking IDF1/HOTA/IDSW ကိုလည်း မတွက်ရသေးပါဘူး။</p>
    <p>λ=1 သည် wiring စစ်ဖို့ အစတန်ဖိုးသာ ဖြစ်ပါတယ်။ ပထမ batch မှာ detection gradient က motion gradient ထက် အများကြီးကြီးနေပါတယ်။ Data ပမာဏနှင့် loss balance ကို validation အခြေခံပြီး ထပ်ပြင်ဖို့ လိုပါတယ်။</p></section>
    <section><h2>၆။ နောက်တစ်ဆင့်မှာ လုပ်ရမည့်အရာ</h2><ol>
    <li>Train/validation/test scene ကို ကြိုခွဲပြီး လှုပ်ရှားမှုနှင့် gap ပိုစုံသော frame pairs စုပါမယ်။ ဤ pilot scenes များကို ယခင် research မှာလည်း ကြည့်ပြီးသားဖြစ်လို့ မထိထားဖူးတဲ့ test လို့ မခေါ်ပါဘူး။</li>
    <li>Training မှာ previous GT box သုံးထားတဲ့ teacher forcing ကို past tracker box/noise နှင့် နှိုင်းစမ်းပါမယ်။ Current GT က targets အတွက်သာ ဖြစ်ရပါမယ်။ MOT ignore/distractor policy ကိုလည်း သတ်မှတ်ရပါမယ်။</li>
    <li>Zero motion၊ Kalman constant velocity၊ frozen MLP၊ detection-only fine-tuning နှင့် shared motion model ကို တူညီသော setup ဖြင့် နှိုင်းပါမယ်။</li>
    <li>Learned center ကို matching geometry ထဲ စတင်ထည့်ပြီး တူညီသော motion ကို နှစ်ခါပေါင်းမိခြင်း မဖြစ်အောင် စစ်ပါမယ်။ လက်ရှိ Kalman inference adapter မတပ်ရသေးပါဘူး။</li>
    <li>နောက်ဆုံးမှ full-sequence IDF1/HOTA၊ IDSW၊ FP/FN၊ occlusion gap အလိုက် recovery ကို တိုင်းပါမယ်။ Motion error သာကောင်းတာနဲ့ ID မှန်မယ်လို့ မအာမခံပါဘူး။</li></ol></section>
    <section><h2>၇။ ဆရာကို လွယ်လွယ်ပြောနိုင်သည့် Korean script</h2>
    <p lang="ko">교수님께서 말씀하신 대로, YOLOv8의 내부 특징을 검출과 움직임 예측에 함께 사용하는 모델을 만들었습니다. 이전 프레임과 현재 프레임의 특징을 작은 MLP에 넣어서 이동량을 예측합니다. 움직임 손실이 MLP뿐 아니라 YOLO의 Backbone과 Neck까지 역전파되는 것을 확인했습니다. 다만 현재는 작은 데이터로 구현을 검증한 단계입니다. 검증 결과는 아직 단순한 무이동 기준보다 좋지 않았고, 추적 성능도 아직 평가하지 않았습니다. 다음에는 학습 데이터를 늘리고 손실 비중을 조정한 뒤, 기존 Kalman 방식과 같은 조건에서 비교하겠습니다.</p>
    <p>“ဆရာပြောသလို YOLO feature ကို detection နဲ့ motion နှစ်မျိုးလုံး မျှသုံးတဲ့ model ကို တည်ဆောက်ထားပါတယ်။ Motion loss က shared YOLO layers ဆီ backpropagation ပြန်ရောက်တာ စစ်ပြီးပါပြီ။ အခုက implementation အတည်ပြုသည့် အဆင့်သာဖြစ်ပြီး performance တိုးတက်ကြောင်း မပြောနိုင်သေးပါဘူး။ Data တိုးပြီး loss balance ပြင်ကာ Kalman baseline နဲ့ တူညီသော အခြေအနေမှာ နှိုင်းပါမယ်။”</p></section>
    <small>Pretrained detector နှင့် native detection loss: Ultralytics; motion sampler/MLP နှင့် training integration: ဤ project ၏ custom extension။ Reference: <a href="https://docs.ultralytics.com/reference/nn/tasks/">DetectionModel</a> · <a href="https://docs.ultralytics.com/reference/utils/loss/">Detection loss</a></small></main></html>'''
    (out / 'explanation_my.html').write_text(doc)
    provenance = dict(pretrained_weights=str(DETECTOR / 'weights/yolov8n.pt'),
                      pretrained_weights_sha256=digest(DETECTOR / 'weights/yolov8n.pt'),
                      files={str(p.relative_to(HERE)): digest(p) for p in HERE.rglob('*')
                             if p.is_file() and p.suffix in ('.py', '.md', '.json', '.csv') and '__pycache__' not in str(p)})
    (out / 'delivery_manifest.json').write_text(json.dumps(provenance, indent=2))
    print(out / 'explanation_my.html')


if __name__ == '__main__':
    main()
