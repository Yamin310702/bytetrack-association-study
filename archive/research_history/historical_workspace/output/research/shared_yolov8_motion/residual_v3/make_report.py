"""Easy residual explanation, real training curves, all-seed outcomes and a clip."""
import base64
import csv
import html
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/residual_yolo_matplotlib')
import settings as s
import tracking
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return list(csv.DictReader(path.open()))


def embedded(path):
    return '<img alt="Measured experiment figure" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '">'


def figures():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), layout='constrained')
    for arm, color, label in [('frozen_residual', '#7966c4', 'Frozen YOLO + residual'),
                               ('shared_residual', '#168d82', 'Shared YOLO + residual')]:
        histories = [read(s.OUT / 'models' / f'{arm}_s{seed}/epochs.csv') for seed in s.SEEDS]
        training = np.asarray([[float(r['train_residual_loss']) for r in rows[1:]] for rows in histories])
        validation = np.asarray([[float(r['validation_residual_loss']) for r in rows] for rows in histories])
        for ax, values, x in [(axes[0], training, np.arange(1, s.EPOCHS + 1)),
                              (axes[1], validation, np.arange(s.EPOCHS + 1))]:
            mean, std = values.mean(0), values.std(0, ddof=1)
            ax.plot(x, mean, color=color, label=label)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=.14)
    baseline = float(histories[0][0]['validation_zero_loss'])
    axes[1].axhline(baseline, ls='--', color='#647384', label='Original KF / zero correction')
    axes[0].set_title('Training residual loss falls')
    axes[1].set_title('Validation loss mostly rises: more epochs are not a win')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Residual loss (same definition)')
        ax.legend(fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('12 epochs × 3 seeds per arm | mean ± sample standard deviation', fontsize=13)
    fig.savefig(s.OUT / 'training_curves.png', dpi=170, facecolor='white')
    plt.close(fig)
    selected = read(s.OUT / 'selected_evaluation_metrics.csv')
    controlled = read(s.OUT / 'controlled_evaluation_metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), layout='constrained')
    labels, idf1, ids, colors = [], [], [], []
    for arm, short, color in [('frozen_residual', 'Frozen', '#7966c4'), ('shared_residual', 'Shared', '#168d82')]:
        for seed in s.SEEDS:
            q = [r for r in selected if r['arm'] == arm and int(r['seed']) == seed][0]
            labels.append(f'{short}\nseed{str(seed)[-2:]}')
            idf1.append(float(q['delta_IDF1_vs_warm']))
            ids.append(float(q['delta_IDSW_vs_warm']))
            colors.append(color)
    for ax, values, title in [(axes[0], idf1, 'Selected pipeline: IDF1 change vs warm KF'),
                               (axes[1], ids, 'Selected pipeline: IDSW change vs warm KF')]:
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=9)
        ax.axhline(0, color='#526273', lw=1)
        ax.set_ylim(min(-.1, min(values) - .15), max(.1, max(values) + .15))
        ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Full625-frame evaluation | zero/fallback rows are not learned gains', fontsize=13)
    fig.savefig(s.OUT / 'selected_deltas.png', dpi=170, facecolor='white')
    plt.close(fig)


def movie():
    selections = [json.loads((s.OUT / 'selection' / f'{arm}_s{seed}.json').read_text())
                  for arm in s.ARMS for seed in s.SEEDS]
    # Choose by activation status alone, never by evaluation score.
    selected = next((q for q in selections if q['residual_active']), selections[0])
    identity = f"{selected['arm']}_s{selected['seed']}"
    choice = selected['selected']
    group = 'warm' if choice['source'] == 'warm_baseline' else identity
    method = 'warm_KF' if group == 'warm' else choice['method']
    scene, gid, center = 'MOT17-02-FRCNN', 34, 108
    info = json.loads(s.SPLIT.read_text())[scene]
    old = np.loadtxt(s.V2 / 'results/MOT17/trackers/joint_MLP/data' / (scene + '.txt'), delimiter=',', ndmin=2)
    new = np.loadtxt(tracking.paths('evaluation') / 'MOT17/trackers' / method / 'data' / (scene + '.txt'), delimiter=',', ndmin=2)
    old_matches = {(int(r['frame'])): r['matched_track_id'] for r in read(s.V2 / 'results/failure_case_CLEAR_matches.csv')
                   if r['variant'] == 'joint_MLP'}
    new_matches = {int(r['frame']): r['track_id'] for r in
                   read(tracking.paths('evaluation') / 'evaluations' / group / 'CLEAR_matches.csv')
                   if r['sequence'] == scene and r['variant'] == method and int(r['gt_id']) == gid}
    gt = np.loadtxt(s.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
    width, height, head = 640, 360, 68
    caption = 'Residual selected' + (' (fallback)' if not selected['residual_active'] else f" alpha{choice['alpha']}")
    def draw(f):
        original = info['first_original_frame'] + f - 1
        source = cv2.imread(str(s.DATA / scene / 'img1' / f'{original:06d}.jpg'))
        panels = []
        for label, predictions, matches in [('Old absolute motion MLP', old, old_matches), (caption, new, new_matches)]:
            panel = np.zeros((height + head, width, 3), np.uint8)
            panel[head:] = cv2.resize(source, (width, height))
            cv2.putText(panel, f'{label} | frame{original}', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
            tid = matches.get(f, '')
            text = f'GT{gid} -> T{tid}' if tid != '' else f'GT{gid}: no CLEAR match'
            cv2.putText(panel, text, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 255, 255), 1, cv2.LINE_AA)
            sx, sy = width / source.shape[1], height / source.shape[0]
            for r in predictions[predictions[:, 0] == f]:
                tid = int(r[1]); x, y, w, h = r[2:6]
                p, z = (round(x * sx), round(y * sy) + head), (round((x + w) * sx), round((y + h) * sy) + head)
                color = (80 + tid * 41 % 160, 80 + tid * 67 % 160, 80 + tid * 97 % 160)
                cv2.rectangle(panel, p, z, color, 1)
                cv2.putText(panel, f'T{tid}', (p[0], max(head + 12, p[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            target = gt[(gt[:, 0] == f) & (gt[:, 1] == gid)]
            if len(target):
                x, y, w, h = target[0, 2:6]
                cv2.rectangle(panel, (round(x * sx), round(y * sy) + head),
                              (round((x + w) * sx), round((y + h) * sy) + head), (0, 255, 255), 2)
            panels.append(panel)
        return np.concatenate(panels, 1)
    video = s.OUT / 'absolute_vs_selected_residual.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (width * 2, height + head))
    assert writer.isOpened()
    for frame in range(center - 20, center + 21):
        writer.write(draw(frame))
    writer.release()
    cv2.imwrite(str(s.OUT / 'residual_example.jpg'), np.concatenate((draw(center - 1), draw(center)), 0))
    capture = cv2.VideoCapture(str(video)); decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == 41
    s.save(s.OUT / 'video_provenance.json', dict(scene=scene, GT=gid, original_switch_frame=409,
           selected_identity=identity, method=method, residual_active=selected['residual_active'],
           choice_basis='First active selection, otherwise first selection; not evaluation score.',
           local_frames=[88, 128], decoded_frames=decoded, playback_fps=10, source_fps=30,
           note='Old failure chosen in v2. Visual example of preserving KF, not proof of a newly learned improvement. GT annotation offline only.',
           sha256=s.digest(video)))


def main():
    checks = json.loads((s.OUT / 'checks.json').read_text())
    figures()
    movie()
    selected = read(s.OUT / 'selected_evaluation_metrics.csv')
    means = read(s.OUT / 'mean_metrics.csv')
    baseline = checks['warm_reference_metrics']
    cells = ''
    for q in selected:
        cells += '<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in
                 [q['arm'], q['seed'], q['epoch'], q['alpha'], q['source'],
                  f"{float(q['IDF1']):.3f}", f"{float(q['HOTA']):.3f}", q['IDSW']]) + '</tr>'
    mean_cells = ''
    for q in means:
        mean_cells += '<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in
                     [q['arm'], q['method'], f"{float(q['IDF1_mean']):.3f}",
                      f"{float(q['HOTA_mean']):.3f}", f"{float(q['IDSW_mean']):.3f}"]) + '</tr>'
    ntrain = checks['data']['train']; nval = checks['data']['validation']
    doc = f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Residual Correction — Learning and More Training</title><style>
    body{{margin:0;background:#f1f5f8;color:#243246;font:17px/1.95 "Myanmar Text","Noto Sans Myanmar",sans-serif}}main{{max-width:1180px;margin:auto;padding:32px 24px}}
    section{{background:white;padding:25px 30px;border-radius:18px;margin:22px 0}}h1{{font-size:30px;line-height:1.5}}h2{{font-size:23px;color:#5544a8}}
    table{{border-collapse:collapse;width:100%;font:14px/1.8 sans-serif}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #e1e7ee}}th{{background:#f1edfb}}
    img,video{{width:100%;height:auto}}.note{{border-left:5px solid #d99c42;background:#fff9ec;padding:15px 20px}}.eq{{background:#eaf6f2;border-radius:12px;padding:18px 22px;font:18px/1.8 monospace}}
    small{{color:#627485}}a{{color:#5544a8}}code{{background:#eff2f7;padding:3px 6px}}@media print{{section{{break-inside:avoid}}body{{background:white}}video{{display:none}}}}
    </style><main><small>2026-12-01 · YOLOv8n residual correction v3 · implementation + actual training + validation selection</small>
    <h1>Kalman ကို အခြေခံပြီး correction ကိုသာ သင်ယူခြင်း</h1>
    <p>Residual model အသစ်ကို တည်ဆောက်ပြီး <b>{checks['model_count']} models × {checks['epochs_each']} epochs</b> train လုပ်ထားပါတယ်။ Training နမူနာ {ntrain['objects']:,} ခု၊ optimizer updates စုစုပေါင်း {checks['total_optimizer_updates']:,} ကြိမ် ဖြစ်ပါတယ်။ Model တည်ဆောက်မှုနှင့် backpropagation စစ်ပြီးပါပြီ။ လက်ရှိရလဒ်ကိုတော့ <b>neural tracking တိုးတက်မှု ခိုင်မာကြောင်း မပြောနိုင်သေးပါဘူး</b>။</p>
    <section><h2>၁။ Residual correction ဆိုတာ ဘာလဲ?</h2>
    <p>Kalman က လူရဲ့ center ကို (100,80) လို့ ခန့်မှန်းထားတယ် ဆိုပါစို့။ Network က နေရာတစ်ခုလုံးကို အသစ်မတွက်ဘဲ “ညာဘက် 2 pixels၊ အပေါ် 1 pixel ထပ်ပြင်” လို့ သင်ယူပါတယ်။ အဖြေက (102,79) ဖြစ်ပါတယ်။</p>
    <div class="eq">Final matching center = Kalman center + α × learned correction<br>(100,80) + 1 × (+2,−1) = (102,79)<br>α=0 → original Kalman; α=0.25 → (100.5,79.75)</div>
    <p>အရင် absolute MLP မှာ center တစ်ခုလုံးကို neural prediction နဲ့ အစားထိုးလို့ အလုပ်လုပ်နေသော track တွေ ပျက်ခဲ့ပါတယ်။ အသစ်မှာ KF ကို အခြေခံထားပြီး ပြင်ဆင်ချက်ကိုသာ သင်ပါတယ်။ ဒါက <a href="https://arxiv.org/abs/1512.03385">residual learning</a> အယူအဆကို ကိုယ်ပိုင် tracking model တွင် အသုံးချထားခြင်း ဖြစ်ပါတယ်။ ဒီ paper က ယခု tracker ကောင်းမယ်လို့ သက်သေပြထားတာ မဟုတ်ပါဘူး။</p></section>
    <section><h2>၂။ အသုံးပြုထားသည့် equations</h2><div class="eq">c_KF = center of F × previous KF state<br>target r* = (c_GT − c_KF) / (last_width,last_height)<br>δ = 0.25 × tanh(MLP(features,context))<br>c_match = c_KF + α × (last_width,last_height) × δ<br>L_res = SmoothL1(δ,r*, beta=0.1) + 0.01 × mean(δ²)<br>L_joint = L_detection + 10 × L_res</div>
    <p>ဥပမာ box အကျယ်50၊ အမြင့်100 pixels ဖြစ်ရင် correction(+2,−1) ကို normalized units ဖြင့် (+0.04,−0.01) လို့ သင်ပါတယ်။ Output ကို tanh ဖြင့် ကန့်သတ်ထားလို့ α=1 မှာ တစ်ဘက်စီ correction က source box အကျယ်/အမြင့်ရဲ့ 25% ထက် မကျော်ပါဘူး။ Target ကိုတော့ clip မလုပ်ထားပါဘူး။ လိုအပ်သော correction အရမ်းကြီးရင် ဒီ model ရဲ့ capacity အပြင် ဖြစ်နိုင်ပါတယ်။</p>
    <p>Zero output layer နဲ့ စတင်ထားလို့ အစမှာ δ=0 ဖြစ်ပါတယ်။ Zero correction ဖြစ်တဲ့အခါ geometry ကို ပြန်တွက်မနေဘဲ original tracker ကို တိုက်ရိုက်သုံးပါတယ်။ ဒါကြောင့် 625 frames အားလုံးမှာ original warm-KF output နဲ့ အတိအကျတူကြောင်း စစ်နိုင်ခဲ့ပါတယ်။</p>
    <p class="note">Zero initialization က အစမှာ baseline တူကြောင်းပဲ အာမခံပါတယ်။ Training ပြီးနောက် ပိုကောင်းမယ်လို့ မအာမခံပါဘူး။ ထို့ကြောင့် validation selection မှာ epoch0 နှင့် α0 ကိုပါ ချန်ထားပါတယ်။</p></section>
    <section><h2>၃။ Network ထဲ ဘာတွေ ထည့်သလဲ?</h2>
    <p>YOLOv8n ရဲ့ P3 maps မှ previous/current visual features နှင့် difference စုစုပေါင်း 1,728 values ကို သုံးပါတယ်။ အဲဒီ visual input နဲ့ context18 ခုကို ပေါင်းပြီး <code>1746 → 128 ReLU → 64 ReLU → 2 → tanh×0.25</code> head ကို သင်ပါတယ်။ LayerNorm ပါဝင်သော head တွင် parameter <b>{checks['head_parameters']:,}</b> ခု ရှိပါတယ်။</p>
    <table><tr><th>Context အုပ်စု</th><th>Values</th><th>ဘာအတွက်လဲ?</th></tr>
    <tr><td>နောက်ဆုံး box center/size</td><td>4</td><td>လူဘယ်နေရာမှာ နောက်ဆုံးတွေ့ခဲ့သလဲ?</td></tr>
    <tr><td>KF displacement နှင့် velocity</td><td>4</td><td>Kalman က ဘယ်ဘက်ကို ဘယ်လောက်ရွေ့မယ် ထင်သလဲ?</td></tr>
    <tr><td>Predicted uncertainty</td><td>2</td><td>ခန့်မှန်းချက် ဘယ်လောက် မသေချာသလဲ?</td></tr>
    <tr><td>Predicted size ratios</td><td>2</td><td>အရွယ်အစား ခန့်မှန်းမှု ပြောင်းနေသလား?</td></tr>
    <tr><td>Elapsed time/gap</td><td>2</td><td>နောက်ဆုံးတွေ့ပြီး ဘယ်လောက်ကြာပြီလဲ?</td></tr>
    <tr><td>Last score နှင့် history count</td><td>2</td><td>နောက်ဆုံး detection နှင့် track history အခြေအနေ</td></tr>
    <tr><td>နောက်ဆုံး observations နှစ်ခုမှ velocity</td><td>2</td><td>လက်တွေ့တွေ့ခဲ့သော လှုပ်ရှားမှု</td></tr></table>
    <p>Current search region ကို current GT ပေါ် မတင်ပါဘူး။ KF predicted center ပတ်လည်မှာ uncertainty အလိုက် 2× မှ 4× source-box-size အတွင်း ချဲ့ထားပါတယ်။ GT ID၊ scene ID သို့မဟုတ် အနာဂတ် observation ကို neural input မပေးထားပါဘူး။</p></section>
    <section><h2>၄။ Backpropagation ဘယ်လိုပြန်သွားသလဲ?</h2>
    <p>Frozen arm မှာ YOLO ကို freeze လုပ်ပြီး cached features ပေါ်က residual head ကိုသာ train လုပ်ပါတယ်။ Shared arm မှာ detection loss နှင့် residual loss တို့က YOLO Backbone/Neck ဆီပါ ပြန်သွားပါတယ်။ Kalman/Hungarian/NMS ကို gradient မဖြတ်ပါဘူး။</p>
    <p>အတိအကျ zero output weights ရှိတဲ့ ပထမ step မှာ motion gradient က shared layers ဆီ zero ဖြစ်တာ မှန်ပါတယ်။ Output head တစ်ကြိမ် update လုပ်ပြီးနောက် motion gradient က Backbone သို့ <b>{checks['tests']['motion_backbone_gradient_after_head_step']:.8f}</b>၊ Neck သို့ <b>{checks['tests']['motion_neck_gradient_after_head_step']:.8f}</b> ရောက်ကြောင်း စစ်ထားပါတယ်။ Current GT targets ကို ပြောင်းလိုက်လည်း forward prediction မပြောင်းကြောင်း စစ်ထားပါတယ်။</p></section>
    <section><h2>Backpropagation ကို ကိန်းဂဏန်းနဲ့ နားလည်ရန်</h2>
    <p>သဘောတရားအတွက် 1D ဥပမာသာ ယူပါမယ်။ KF=100၊ GT=103၊ box width=50 ဖြစ်ရင် target residual က3/50=0.06 ဖြစ်ပါတယ်။ Model က0.02 ခန့်မှန်းထားရင် corrected center က101 ဖြစ်ပြီး targetထက် နည်းနေပါတယ်။</p>
    <div class="eq">Toy squared loss = 0.5 × (0.02−0.06)² = 0.0008<br>Gradient with respect to residual = 0.02−0.06 = −0.04<br>If residual were a trainable bias: 0.02−0.1×(−0.04)=0.024<br>New center =100+50×0.024=101.2</div>
    <p>အနုတ် gradient ကြောင့် residual ကို တိုးပေးပြီး GTဘက် နီးလာပါတယ်။ ဒီဥပမာက outputကို trainable bias တစ်ခုလိုယူပြီး squared loss/SGD ဖြင့် ရှင်းပြတာသာ ဖြစ်ပါတယ်။ တကယ့် experiment မှာ SmoothL1 နှင့် AdamW ကိုသုံးပြီး residual output တစ်ခုတည်းကို တိုက်ရိုက်ပြင်တာမဟုတ်ဘဲ MLP/shared-YOLO weights တွေကို chain rule ဖြင့် ပြင်ပါတယ်။</p></section>
    <section><h2>၅။ ဒီတစ်ကြိမ် ဘယ်လောက်ပို train လုပ်ခဲ့သလဲ?</h2>
    <ul><li>Train: MOT17-04/05/11 first halves၊ pairs {ntrain['pairs']} ခု၊ supervised transitions {ntrain['objects']:,} ခု။ ဒီနမူနာတွေက လူ {ntrain['objects']:,} ဦး မတူညီတာ မဟုတ်ပါဘူး။ Scene နှင့် GT ID အလိုက် training identities {checks['unique_training_people']} ခု ဖြစ်ပါတယ်။</li>
    <li>Validation motion pairs: MOT17-09/13၊ pairs {nval['pairs']} ခု၊ transitions {nval['objects']} ခု။</li>
    <li>Frozen/shared arms၊ seed3ခု၊ model6ခု၊ modelတစ်ခုစီ12epochs/2880updates။ အရင် v2 က 6epochs/432updates တစ်ခုစီ ဖြစ်ပါတယ်။</li>
    <li>Training gaps1/2/4/8 ကို real source KF snapshot မှ measurement updates မပေးဘဲ simulate လုပ်ထားပါတယ်။ ဒါတွေက real occlusion episode အရေအတွက် မဟုတ်ပါဘူး။</li>
    <li>Validation tracking: scene09/13 second-half windows အပြည့်636frames။ α∈{{0,0.25,0.5,1}} နှင့် warm baseline ကို နှိုင်းပြီး IDF1/HOTA အခြေခံရွေးပါတယ်။</li>
    <li>Evaluation tracking: scene02/10 windows အပြည့်625frames။ ရွေးချယ်မှုကို evaluation score ဖြင့် မလုပ်ထားပါဘူး။ သို့သော် scenes အားလုံးကို အရင်ကလည်း လေ့လာပြီးသား ဖြစ်လို့ exploratory development results သာ ဖြစ်ပါတယ်။</li></ul>
    {embedded(s.OUT / 'training_curves.png')}
    <p class="note">အရင် absolute-motion error 0.638 နဲ့ ဒီ residual-task error 0.163 ကို တိုက်ရိုက်နှိုင်းပြီး အများကြီးတိုးတက်တယ်လို့ မပြောရပါဘူး။ Dataset၊ KF history နှင့် prediction target ပြောင်းထားပါတယ်။ ဒီ task မှာ 0.163 က neural correction မသုံးသော <b>Kalman baseline</b> ရဲ့ error ဖြစ်ပါတယ်။</p></section>
    <section><h2>၆။ Validation က ဘယ် model ကို ရွေးခဲ့သလဲ?</h2>
    <p>Model6ခုထဲမှာ epoch0 ကိုရွေးသည့် model <b>{checks['epoch0_selected']} ခု</b> ရှိပါတယ်။ နောက်ဆုံး selected pipeline တွေထဲမှာ learned residual ကို တကယ်အသုံးပြုနေသည့် setting <b>{checks['selected_residual_active']}/6</b> ခု ဖြစ်ပါတယ်။ ကျန် baseline/fallback ရလဒ်တွေကို neural improvement လို့ မရေတွက်ရပါဘူး။</p>
    <table><tr><th>Arm</th><th>Seed</th><th>Epoch</th><th>α</th><th>Source</th><th>IDF1</th><th>HOTA</th><th>IDSW</th></tr>{cells}</table>
    {embedded(s.OUT / 'selected_deltas.png')}
    <p>Warm KF reference: IDF1 <b>{baseline['IDF1']:.3f}</b>၊ HOTA <b>{baseline['HOTA']:.3f}</b>၊ IDSW <b>{baseline['IDSW']}</b>။ ဒီ reference ကို original v2 outputs 625 frames နှင့် အတိအကျ ပြန်တူကြောင်း စစ်ထားပါတယ်။</p></section>
    <section><h2>၇။ Raw correction နဲ့ selected pipeline ကို ခွဲကြည့်ပါ</h2>
    <p>အောက်ပါဇယားက seed3ခုရဲ့ mean ဖြစ်ပါတယ်။ <b>checkpoint_KF</b> က အဲဒီ checkpoint ရဲ့ detector ကိုသုံးပြီး correction ပိတ်ထားတာပါ။ <b>raw_residual_alpha1</b> က validation-selected epoch ရဲ့ correction အပြည့်ကို သုံးထားတာပါ။ <b>validation_selected</b> က validation နဲ့ ရွေးထားသော α သို့မဟုတ် warm fallback ဖြစ်ပါတယ်။</p>
    <table><tr><th>Arm</th><th>Method</th><th>Mean IDF1</th><th>Mean HOTA</th><th>Mean IDSW</th></tr>{mean_cells}</table>
    <p>Mean IDSW က fractional ဖြစ်နိုင်ပါတယ်—seedသုံးခုရဲ့ ပျမ်းမျှဖြစ်လို့ပါ။ Standard deviations၊ FP/FN/Frag နှင့် seedတစ်ခုချင်းစီကို CSV files ထဲ ထည့်ထားပါတယ်။ ဒီ seedအရေအတွက်နဲ့ tiny differences ကို statistically significant လို့ မဆိုပါဘူး။ Frame chunks ရဲ့ IDF1/HOTA ကို ပျမ်းမျှမယူထားပါဘူး။</p></section>
    <section><h2>၈။ Video နဲ့ နားလည်ရန်</h2><img src="residual_example.jpg" alt="Real old absolute MLP versus selected residual pipeline"><video controls preload="metadata" src="absolute_vs_selected_residual.mp4"></video>
    <p><a href="absolute_vs_selected_residual.mp4">Result video</a> — အရင်က ရွေးထားသော GT34 failure case ကို သုံးပြီး old absolute MLP နှင့် selected residual pipeline ကို နှိုင်းပြထားပါတယ်။ Old MLP မှာ T10→T9 ပြောင်းသည့် နေရာကို မြင်နိုင်ပါတယ်။ အဝါရောင် GT ကို offline reference အနေနဲ့သာ ဆွဲထားပါတယ်။</p>
    <p class="note">ဒီ clip က Kalman ကို ထိန်းထားခြင်းကြောင့် ပျက်စီးမှုကို ရှောင်နိုင်ပုံ ပြတာပါ။ Learned residual က ID switch ကို အသစ်ဖြေရှင်းနိုင်ပြီဆိုသော သက်သေ မဟုတ်ပါဘူး။ Model ကို active-selection ဖြစ်/မဖြစ် အပေါ်မူတည်ပြီး ရွေးပြထားခြင်းသာ ဖြစ်ပြီး evaluation score အကောင်းဆုံး seed ကို ရွေးပြထားတာ မဟုတ်ပါဘူး။ Playback10FPS၊ source30FPS ဖြစ်ပါတယ်။</p></section>
    <section><h2>၉။ ဒီရလဒ်က ဘာသင်ပေးသလဲ?</h2><ol>
    <li><b>Residual model က baseline-preserving starting point ပေးနိုင်ပါတယ်။</b> ဒါပေမယ့် train လုပ်ပြီးရင် ပိုကောင်းမယ်လို့ အာမခံမပေးပါဘူး။</li>
    <li><b>Training loss ကျပြီး validation loss တက်နေပါတယ်။</b> ပိုများသော epochs တစ်ခုတည်းက ဖြေရှင်းချက် မဖြစ်ကြောင်း တွေ့ရပါတယ်။ ဒီ pattern က training conditions ကို အလွန်လိုက်ဖက်သွားခြင်း၊ scene distribution ပြောင်းခြင်းတို့နှင့် ကိုက်ညီပါတယ်။ ဘယ်အကြောင်းရင်း ဘယ်လောက်သက်ရောက်သည်ကို သီးခြား ablation လိုပါသေးတယ်။</li>
    <li><b>2,455 examples ထက် လွတ်လပ်သော motion/scene diversity က အရေးကြီးပါတယ်။</b> ဤ labels တွေက real detection-based states မှ စပေမယ့် gapsကို simulate လုပ်ထားပြီး endpoint visibility≥0.3 သာပါပါတယ်။ Severe occlusion/wrong-owner tracks အတွက် သင်ယူမှု မလုံလောက်နိုင်ပါဘူး။</li>
    <li><b>Residual geometry က identity classifier မဟုတ်ပါဘူး။</b> လူမှားနေသော box ကို motionတစ်ခုတည်းနဲ့ အမြဲခွဲမရပါဘူး။ Detection box မရှိသော FN ကိုလည်း center correction နဲ့ အသစ်ထုတ်ပေးလို့ မရပါဘူး။ Low-score recovery scopeကိုလည်း မပြောင်းထားပါဘူး။ ကြားထဲ frameတစ်ခုသာ လွတ်သော track ကို low-score recovery ခွင့်ပေးထားပြီး၊ ပိုရှည်သော gapမှာ low-score box ရှိနေရင် geometryမှန်သော်လည်း ဒီ stageတွင် ချိတ်ခွင့်မရပါဘူး။ High-score matching ကတော့ retained lost tracks ကို ဆက်စမ်းပါတယ်။</li></ol></section>
    <section><h2>၁၀။ နောက်စမ်းသပ်မှုကို ဘယ်လိုရွေးသင့်သလဲ?</h2>
    <p>Epochs ထပ်တိုးမည့်အစား <b>ပိုသေးသော residual head နှင့် context-only/visual-feature ablation</b> ကို validation ပေါ်မှာ အရင်ခွဲစစ်သင့်ပါတယ်။ Headအရွယ်235k parameters ကို dataနှိုင်းယှဉ်ပြီး လျှော့စမ်းနိုင်ပါတယ်။ Actual lost-track rollouts၊ မတူသော camera motions နှင့် visibilityအုပ်စုများကို dataအဖြစ် တိုးသင့်ပါတယ်။ 320→640 detector coverage ကိုလည်း trackerမပြောင်းဘဲ သီးခြားစစ်သင့်ပါတယ်။ ဒီအချက်တွေကို ယခု experiment မှာ စမ်းပြီးသားလို့ မဆိုပါဘူး။</p></section>
    <section><h2>ဆရာကို လွယ်လွယ်ပြောရန် Korean script</h2>
    <p lang="ko">지난 실험에서는 MLP가 Kalman의 위치 예측을 완전히 바꾸면서 오히려 ID switch가 늘었습니다. 그래서 이번에는 Kalman 예측을 기본으로 두고, 작은 보정값만 학습하는 residual 모델을 구현했습니다. 보정값을 처음에는0으로 두어서 기존 결과와 완전히 같은지625프레임에서 확인했습니다. 실제 검출 결과에서 만든 Kalman 상태와 관측 누락을 모사한 데이터를 사용했고, 두 가지 학습 조건을 세 개의 seed로 각각12epoch 학습했습니다. 하지만 학습 손실이 줄어도 검증 성능이 계속 좋아지지는 않았습니다. 검증에서 보정하지 않는 기준을 선택한 경우도 많았습니다. 따라서 아직 신경망으로 추적 성능이 확실히 좋아졌다고 말하기는 어렵습니다. 다음에는 단순히 더 오래 학습하기보다, 더 작은 모델과 다양한 실제 lost-track 데이터를 비교하겠습니다.</p>
    <p>“အရင် MLP က Kalman prediction ကို အပြည့်ပြောင်းလို့ ID switch တက်ခဲ့ပါတယ်။ ဒီအကြိမ်မှာ ပြင်ဆင်ချက်ငယ်ကိုသာ သင်တဲ့ residual model ကို တည်ဆောက်ပြီး seed3ခု၊12epochsစီ train လုပ်ထားပါတယ်။ Training loss ကျသော်လည်း validation မကောင်းလာသည့် model များရှိလို့ correction မသုံးသည့် baseline ကိုပါ ချန်ထားပါတယ်။ အခုထိ neural tracking အကျိုးတိုးတက်မှုကို ခိုင်မာတယ်လို့ မပြောနိုင်သေးပါဘူး။”</p></section>
    <small>References: <a href="https://arxiv.org/abs/1512.03385">Residual learning principle</a> · <a href="https://docs.pytorch.org/docs/stable/nn.init.html">PyTorch zero initialization</a>. Pretrained YOLO/native detection loss: Ultralytics. Own KF/Hungarian, custom residual/integration. All scenes previously inspected; development results, no independent generalization/significance claim.</small>
    </main></html>'''
    (s.OUT / 'report_my.html').write_text(doc)
    delivery = dict(checks=checks,
           code_sha256={p.name: s.digest(p) for p in s.HERE.glob('*.py')},
           artifacts={p.name: s.digest(p) for p in s.OUT.iterdir() if p.is_file() and p.name != 'delivery_checks.json'})
    s.save(s.OUT / 'delivery_checks.json', delivery)
    print(s.OUT / 'report_my.html', flush=True)


if __name__ == '__main__':
    main()
