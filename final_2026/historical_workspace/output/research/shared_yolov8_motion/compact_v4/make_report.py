"""Step-by-step Burmese report, measurements and a real failure-case clip."""
import base64
import json
import html
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/compact_yolo_matplotlib')
import config as c
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def embed(path):
    return '<img alt="Actual measured experiment figure" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '">'


def figures(checks):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout='constrained')
    for ax, arm, color, title in zip(axes, c.ARMS, ['#7060bd', '#168e82'], ['Context-only: 1,170 parameters', 'Visual + context: 7,698 parameters']):
        for i, seed in enumerate(c.SEEDS):
            rows = c.read_csv(c.OUT / 'models' / f'{arm}_s{seed}/epochs.csv')
            summary = json.loads((c.OUT / 'models' / f'{arm}_s{seed}/summary.json').read_text())
            x = [int(r['epoch']) for r in rows]
            y = [float(r['validation_loss']) for r in rows]
            ax.plot(x, y, alpha=.5 + i * .2, label=f'Seed {str(seed)[-2:]}')
            k = summary['selected_epoch']
            ax.scatter(k, y[k], s=45, marker='D')
        ax.axhline(float(rows[0]['validation_zero_loss']), ls='--', color='#657487', label='KF / zero correction')
        ax.set_title(title)
        ax.set_xlabel('Epoch (diamond = selected epoch)')
        ax.set_ylabel('Validation residual loss (lower is better)')
        ax.legend(fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Same frozen YOLO and data | max30 epochs, early stopping patience5', fontsize=13)
    fig.savefig(c.OUT / 'validation_curves.png', dpi=170, facecolor='white')
    plt.close(fig)
    means = [r for r in c.read_csv(c.OUT / 'mean_metrics.csv') if r['method'] == 'selected']
    labels = ['KF reference', 'Context-only\nselected', 'Visual + context\nselected']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout='constrained')
    for ax, key in zip(axes, ['IDF1', 'HOTA', 'IDSW']):
        values = [checks['baseline'][key]] + [float(r[key + '_mean']) for r in means]
        errors = [0.] + [float(r[key + '_std']) for r in means]
        bars = ax.bar(labels, values, yerr=errors, capsize=4, color=['#8291a3', '#7060bd', '#168e82'])
        ax.bar_label(bars, fmt='%.3f' if key != 'IDSW' else '%.2f', padding=7, fontsize=9)
        ax.set_ylim(0, max(v + e for v, e in zip(values, errors)) * 1.25)
        ax.set_title(key + (' (lower is better)' if key == 'IDSW' else ' (higher is better)'))
        ax.tick_params(axis='x', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('625-frame evaluation | mean ± sample SD across3seeds; no clear improvement', fontsize=13)
    fig.savefig(c.OUT / 'tracking_comparison.png', dpi=170, facecolor='white')
    plt.close(fig)


def media():
    selections = [json.loads((c.OUT / 'selection' / f'{arm}_s{seed}.json').read_text()) for arm in c.ARMS for seed in c.SEEDS]
    selected_methods = {q['selected']['method'] for q in selections if q['selected']['alpha'] > 0}
    matches = c.read_csv(c.OUT / 'tracking/evaluation/CLEAR_matches.csv')
    baseline_switches = {(r['sequence'], int(r['frame']), int(r['gt_id'])) for r in matches
                         if r['variant'] == 'KF_reference' and r['IDSW'] == 'True'}
    candidates = [r for r in matches if r['variant'] in selected_methods and r['IDSW'] == 'True'
                  and (r['sequence'], int(r['frame']), int(r['gt_id'])) not in baseline_switches]
    baseline_hits = {(r['sequence'], int(r['frame']), int(r['gt_id'])) for r in matches if r['variant'] == 'KF_reference'}
    both_matched = [r for r in candidates if (r['sequence'], int(r['frame']), int(r['gt_id'])) in baseline_hits]
    candidates = both_matched or candidates
    candidates.sort(key=lambda r: (r['sequence'], int(r['frame']), int(r['gt_id']), r['variant']))
    assert candidates, 'No extra switch example; select a different qualitative example explicitly'
    case = candidates[0]
    scene, frame, gid, method = case['sequence'], int(case['frame']), int(case['gt_id']), case['variant']
    info = json.loads(c.SPLIT.read_text())[scene]
    root = c.OUT / 'tracking/evaluation/MOT17/trackers'
    prediction = {name: np.loadtxt(root / name / 'data' / (scene + '.txt'), delimiter=',', ndmin=2)
                  for name in ['KF_reference', method]}
    lookup = {(r['variant'], int(r['frame'])): r['track_id'] for r in matches
              if r['sequence'] == scene and int(r['gt_id']) == gid and r['variant'] in prediction}
    gt = np.loadtxt(c.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
    first, last = max(1, frame - 20), min(info['validation_frames'], frame + 20)
    target_rows = gt[(gt[:, 0] >= first) & (gt[:, 0] <= last) & (gt[:, 1] == gid)]
    center = np.median(target_rows[:, 2:4] + target_rows[:, 4:6] / 2, axis=0)
    crop_w, crop_h = min(960, info['width']), min(540, info['height'])
    crop_x = int(np.clip(center[0] - crop_w / 2, 0, info['width'] - crop_w))
    crop_y = int(np.clip(center[1] - crop_h / 2, 0, info['height'] - crop_h))
    width, height, head = 640, 360, 68
    def draw(f):
        original = info['first_original_frame'] + f - 1
        source = cv2.imread(str(c.DATA / scene / 'img1' / f'{original:06d}.jpg'))
        panels = []
        for name in prediction:
            panel = np.zeros((height + head, width, 3), np.uint8)
            panel[head:] = cv2.resize(source[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w], (width, height))
            label = 'Kalman baseline' if name == 'KF_reference' else name
            cv2.putText(panel, f'{label} | frame{original}', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .47, (245, 245, 245), 1, cv2.LINE_AA)
            tid = lookup.get((name, f), '')
            earlier = [k for (n, k) in lookup if n == name and k < f]
            old_tid = lookup[name, max(earlier)] if earlier else ''
            text = f'GT{gid} -> T{tid} (CLEAR)' if tid else f'GT{gid}: no CLEAR match'
            if old_tid and old_tid != tid:
                text += f' | last T{old_tid}'
            cv2.putText(panel, text, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 255, 255), 1, cv2.LINE_AA)
            sx, sy = width / crop_w, height / crop_h
            for r in prediction[name][prediction[name][:, 0] == f]:
                tid = int(r[1]); x, y, w, h = r[2:6]
                p, z = (round((x - crop_x) * sx), round((y - crop_y) * sy) + head), (round((x + w - crop_x) * sx), round((y + h - crop_y) * sy) + head)
                color = (80 + tid * 41 % 160, 80 + tid * 67 % 160, 80 + tid * 97 % 160)
                cv2.rectangle(panel, p, z, color, 1)
                cv2.putText(panel, f'T{tid}', (p[0], max(head + 12, p[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            target = gt[(gt[:, 0] == f) & (gt[:, 1] == gid)]
            if len(target):
                x, y, w, h = target[0, 2:6]
                cv2.rectangle(panel, (round((x - crop_x) * sx), round((y - crop_y) * sy) + head),
                              (round((x + w - crop_x) * sx), round((y + h - crop_y) * sy) + head), (0, 255, 255), 2)
            panels.append(panel)
        return np.concatenate(panels, 1)
    video = c.OUT / 'baseline_vs_small_head_failure.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (width * 2, height + head))
    assert writer.isOpened()
    for f in range(first, last + 1):
        writer.write(draw(f))
    writer.release()
    cv2.imwrite(str(c.OUT / 'failure_case.jpg'), np.concatenate((draw(max(1, frame - 1)), draw(frame)), 0))
    capture = cv2.VideoCapture(str(video)); decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == last - first + 1
    c.save(c.OUT / 'video_provenance.json', dict(case=case, local_frames=[first, last],
           original_switch_frame=info['first_original_frame'] + frame - 1,
           decoded_frames=decoded, playback_fps=10, source_fps=info['fps'],
           baseline_matched_at_switch=(scene, frame, gid) in baseline_hits,
           crop_xywh=[crop_x, crop_y, crop_w, crop_h],
           qualitative_case_selected_after_evaluation=True,
           note='First extra IDSW with baseline currently matched, if available; otherwise first extra IDSW. Diagnostic case selection only, not model selection. Real outputs, same detections. GT used for offline annotation/crop only. Rollout evidence, not proof a single update caused the entire error.',
           sha256=c.digest(video)))
    return case


def main():
    checks = json.loads((c.OUT / 'checks.json').read_text())
    figures(checks)
    case = media()
    selected = c.read_csv(c.OUT / 'selected_metrics.csv')
    means = [q for q in c.read_csv(c.OUT / 'mean_metrics.csv') if q['method'] == 'selected']
    baseline = checks['baseline']
    row_html = '<tr><td>Kalman baseline</td>' + ''.join(f'<td>{baseline[k]:.3f}</td>' for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']) + '</tr>'
    for q in means:
        row_html += '<tr><td>' + q['arm'] + '</td>' + ''.join(f"<td>{float(q[k + '_mean']):.3f}</td>" for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']) + '</tr>'
    training_rows = ''
    for q in selected:
        training_rows += '<tr>' + ''.join(f'<td>{html.escape(str(q[k]))}</td>' for k in
                                        ['arm', 'seed', 'epochs_run', 'selected_epoch', 'alpha', 'residual_active']) + '</tr>'
    doc = f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Compact residual experiment — အဆင့်လိုက် ရလဒ်</title><style>
    body{{margin:0;background:#f2f5f9;color:#243246;font:17px/1.95 "Myanmar Text","Noto Sans Myanmar",sans-serif}}main{{max-width:1180px;margin:auto;padding:32px 24px}}
    section{{background:white;border-radius:18px;margin:22px 0;padding:25px 30px}}h1{{font-size:29px;line-height:1.5}}h2{{font-size:23px;color:#5544a8}}img,video{{max-width:100%;height:auto}}
    table{{border-collapse:collapse;width:100%;font:14px/1.8 sans-serif}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #e3e9f0}}th{{background:#f1edfa}}
    .note{{border-left:5px solid #d99c42;background:#fff9ec;padding:15px 20px}}.eq{{background:#eaf6f2;border-radius:12px;padding:18px 22px;font:18px/1.8 monospace}}a{{color:#5544a8}}small{{color:#627485}}@media print{{section{{break-inside:avoid}}body{{background:white}}video{{display:none}}}}
    </style><main><small>2026-12-01 · Compact residual v4 · frozen YOLOv8n · 3 seeds per model</small>
    <h1>Head သေးသွားရင် tracking ပိုကောင်းသလား? အဆင့်လိုက် စမ်းပြီးသည့်ရလဒ်</h1>
    <p>Kalman baseline၊ context-only MLP နှင့် compact visual MLP ကို detections တူတူပေါ်မှာ နှိုင်းပြီးပါပြီ။ Context-only model က validation residual loss ကို သင်ယူနိုင်ပေမယ့် <b>evaluation tracking မှာ headနှစ်မျိုးလုံး အကျိုးတိုးတက်မှု မခိုင်မာသေးပါဘူး</b>။</p>
    <section><h2>အဆင့်၁ — Data နှင့် YOLO ကို ထိန်းထားခြင်း ✓</h2>
    <p>အရင် v3 data ကို ပြန်သုံးပါတယ်။ Train scenes04/05/11 မှ pairs240 / transitions2,455၊ validation scenes09/13 မှ pairs56 / transitions206 ဖြစ်ပါတယ်။ Source KF states က real detector/tracker rollout မှ ထုတ်ထားပြီး gaps1/2/4/8 ကို simulate လုပ်ထားတာပါ။ 2,455real occlusion episodes သို့မဟုတ် လူ2,455ဦး မဟုတ်ပါဘူး။</p>
    <p>YOLOv8n သည် အရင်v2မှာ trainလုပ်ပြီးသား warm checkpoint ဖြစ်ပါတယ်။ <b>ဒီv4စမ်းသပ်မှုတစ်လျှောက် YOLO weights ကို freeze ထားပြီး မပြောင်းပါဘူး။</b> Headနှစ်မျိုးလုံးမှာ detector၊ images၊ thresholds၊ tracker rules၊ data split တူပါတယ်။</p></section>
    <section><h2>အဆင့်၂ — Model နှစ်မျိုး တည်ဆောက်ပြီး စစ်ခြင်း ✓</h2>
    <table><tr><th>Model</th><th>Input</th><th>Architecture</th><th>Trainable head parameters</th></tr>
    <tr><td>Context-only</td><td>KF velocity/displacement၊ uncertainty၊ gap၊ past box/observations စသည့်18 values</td><td>18→32ReLU→16ReLU→2</td><td>1,170</td></tr>
    <tr><td>Compact visual</td><td>Mean-pooled YOLO visual192 + context18</td><td>LayerNorm192 +210→32ReLU→16ReLU→2</td><td>7,698</td></tr></table>
    <p>အရင် residual headမှာ235,458parameters ရှိပါတယ်။ ဒီအရေအတွက်တွေက headသာဖြစ်ပြီး frozen YOLO parameters ကို မထည့်ထားပါဘူး။ Context-only က visual vectorမဖတ်ပေမယ့် YOLO detections မှ ထုတ်သည့် KF context ကို ဆက်သုံးပါတယ်။</p>
    <div class="eq">δ =0.25×tanh(MLP(input))<br>Matching center =KF center +α×last_box_size×δ</div>
    <p>Zero-output layer နဲ့ စပြီး correction=0 မှာ baselineအတိအကျ ဖြစ်စေပါတယ်။ Modelနှစ်ခုလုံး625framesမှာ baselineနဲ့အတိအကျတူကြောင်း၊ actual head updates ဖြစ်ကြောင်း၊ YOLOမပြောင်းကြောင်း၊ checkpoint save/reloadတူကြောင်း စစ်ပြီးပါပြီ။ Context-only ကို visual vectorပြောင်းလည်း predictionမပြောင်းကြောင်းနှင့် compact modelက visualကို တကယ်ဖတ်ကြောင်း စစ်ထားပါတယ်။</p></section>
    <section><h2>အဆင့်၃ — Seed3ခုနှင့် Early stopping ဖြင့် Train ခြင်း ✓</h2>
    <p>Max30epochs၊ validation loss မတိုးတက်သော5epochs ဆက်တိုက်ရင် ရပ်ပါတယ်။ AdamW learning rate0.0001၊ weight decay0.0001၊ gradient clip10 ကို modelနှစ်မျိုးလုံးမှာ တူတူသုံးပါတယ်။</p>
    <div class="eq">Loss =10×[SmoothL1(δ,target,beta0.1)+0.01×mean(δ²)]</div>
    <p>Epoch0 ကိုပါ checkpointအဖြစ် ချန်ထားပါတယ်။ Modelတစ်ခုစီ အမှန်တကယ် trainခဲ့သော epochs၊ validationရွေးသော epochနှင့် trackingရွေးသောα တို့က အောက်ပါအတိုင်း ဖြစ်ပါတယ်။ Optimizer updates စုစုပေါင်း <b>{checks['optimizer_updates']:,}</b> ကြိမ် ဖြစ်ပါတယ်။</p>
    <table><tr><th>Model</th><th>Seed</th><th>Epochs trained</th><th>Selected epoch</th><th>α</th><th>Residual active</th></tr>{training_rows}</table>
    {embed(c.OUT / 'validation_curves.png')}
    <p>Context-only models က validation residual loss ကို သုံးseedလုံးမှာ အနည်းငယ်လျှော့နိုင်ပါတယ်။ ဒါပေမယ့် <b>position-loss ပိုကောင်းတာကို ID tracking ပိုကောင်းတာလို့ မယူရပါဘူး</b>။</p></section>
    <section><h2>အဆင့်၄ — Validation tracking ဖြင့် α ရွေးခြင်း ✓</h2>
    <p>Scene09/13 မှ full636framesမှာ α∈{{0,0.25,0.5,1}} ကို နှိုင်းပြီး IDF1၊ HOTA၊ fewerIDSW အစဉ်ဖြင့် ရွေးပါတယ်။ Tieဖြစ်ရင် baseline/smallerα ကို ဦးစားပေးပါတယ်။ α က correction strengthဖြစ်ပြီး detection confidence threshold မဟုတ်ပါဘူး။</p>
    <p>Selected settings6ခုထဲမှာ learned residualတကယ်သုံးတာ <b>{checks['selected_residual_active']}/6</b> ခုပါ။ Compact visual seed03 က epoch0/α0 baselineဖြစ်ပါတယ်။ ဒီ fallbackကို neural improvementလို့ မရေတွက်ပါဘူး။ Selectionဖိုင် hashes ကို evaluationမစမီ သိမ်းပြီး နောက်မှ မပြောင်းကြောင်း စစ်ထားပါတယ်။</p></section>
    <section><h2>အဆင့်၅ — Evaluation625frames အပြည့်နှိုင်းခြင်း ✓</h2>
    <p>Scene02/10 မှ299+326=625frames၊ resolution320×320 ပေါ်မှာ စမ်းပါတယ်။ အောက်ပါ learned-model rows က seed3ခုရဲ့ mean ဖြစ်ပါတယ်။ IDSW/FP/FN/Frag fractionalဖြစ်တာက meanယူထားလို့ပါ။</p>
    <table><tr><th>Model / selected pipeline</th><th>IDF1↑</th><th>HOTA↑</th><th>IDSW↓</th><th>FP↓</th><th>FN↓</th><th>Frag↓</th></tr>{row_html}</table>
    {embed(c.OUT / 'tracking_comparison.png')}
    <p class="note"><b>အဓိကရလဒ်:</b> Headနှစ်မျိုးလုံးရဲ့ selected mean IDF1က23.043ဝန်းကျင်၊ baselineက23.051ပါ။ IDSWက14မှ mean15.33သို့ တက်ပါတယ်။ FNနှင့်Frag အနည်းငယ်လျော့ပေမယ့် FPနှင့်IDSW တက်လာပါတယ်။ ထို့ကြောင့် consistent tracking improvementလို့ မဆိုနိုင်သေးပါဘူး။</p>
    <p>Metricတစ်ခုချင်းစီကို sequenceအပြည့် evaluateလုပ်ပြီး native combine_sequencesဖြင့် ပေါင်းထားပါတယ်။ Frame chunksရဲ့ IDF1/HOTAကို ပျမ်းမျှမယူထားပါဘူး။ Standard deviations၊ seedတစ်ခုချင်းနှင့် rawα1 ရလဒ်တွေကို CSVထဲ ထည့်ထားပါတယ်။</p></section>
    <section><h2>တကယ့် failure case ကို ကြည့်ရန်</h2>
    <p>{case['sequence']}၊ local frame{case['frame']}၊ GT person{case['gt_id']} မှာ <b>{case['variant']}</b> က ID switchဖြစ်ပြီး အဲဒီ GT/frame မှာ baselineက IDSWမဖြစ်ပါဘူး။ အောက်ပါ clipက ရလဒ်ကြည့်ပြီးမှရွေးသော qualitative diagnosticသာ ဖြစ်ပါတယ်။ Model/αရွေးဖို့ မသုံးထားပါဘူး။</p>
    <img src="failure_case.jpg" alt="Real baseline versus small-head extra identity switch"><video controls preload="metadata" src="baseline_vs_small_head_failure.mp4"></video>
    <p><a href="baseline_vs_small_head_failure.mp4">Videoဖွင့်ရန်</a> · Same images/detections၊ actual track outputs ဖြစ်ပါတယ်။ Baselineက current GTကိုတွေ့နေသော extra-IDSW caseကို ဦးစားပေးရွေးထားပါတယ်။ GTကို offline referenceနှင့် cropနေရာရွေးဖို့သာ သုံးထားပြီး model inputမပေးပါဘူး။ နှစ်ဖက်လုံးတွင် တူညီသော cropကို သုံးပါတယ်။ Source30FPSကို playback10FPSဖြင့် နှေးပြထားပါတယ်။ တစ်ခုတည်းသောframe/updateက အမှားအားလုံးဖြစ်စေတယ်လို့ သက်သေပြထားတာ မဟုတ်ပါဘူး။</p></section>
    <section><h2>ဘာသင်ယူရသလဲ?</h2><ol>
    <li><b>Headသေးသွားရုံနဲ့ ပြဿနာ မပြေလည်သေးပါဘူး။</b> Context-only က validation position-lossကို သင်နိုင်ပေမယ့် evaluation ID continuityအဖြစ် မပြောင်းနိုင်သေးပါဘူး။</li>
    <li><b>Visual features ထည့်ခြင်းက ဒီsetupမှာ clear advantage မပေးသေးပါဘူး။</b> ဒီ ablationမှာ poolingနှင့်parameter countပါ ပြောင်းထားလို့ visual featuresအားလုံး မလိုအပ်ဘူးလို့ မကောက်ချက်ချရပါဘူး။ YOLO featuresကို identity-specific lossဖြင့်လည်း မသင်ထားပါဘူး။</li>
    <li><b>Training contextနှင့် real rollout ကွာနိုင်ပါတယ်။</b> Trainingမှာ GT ownerမှန်ကြောင်း အတည်ပြုထားသော source statesမှ simulated gaps သုံးပါတယ်။ Real trackingမှာ noisy/wrong-owner tracks၊ competing peopleနှင့် available detectionsကွာနိုင်ပါတယ်။ ဒီအချက်က စမ်းသပ်ရန် hypothesisဖြစ်ပြီး အမှားအားလုံးရဲ့ အကြောင်းရင်းလို့ မသက်သေပြရသေးပါဘူး။</li>
    <li><b>Position lossက same-person matching objective မဟုတ်ပါဘူး။</b> GT centerနဲ့ ပိုနီးသော်လည်း အခြားလူရဲ့ boxနဲ့ ချိတ်မိနိုင်ပါတယ်။ Current modelမှာ match/no-match သင်ယူမှု မပါပါဘူး။</li></ol>
    <p>Real annotated low-visibility episodes119ခုမှာ baselineနှင့် selected pipelinesအားလုံး same-ID return2ခုသာ ရပါတယ်။ Anchorမတွေ့သည့် cases110–111ခုရှိလို့ real occlusion improvementကို ခိုင်မာစွာ မသုံးသပ်နိုင်သေးပါဘူး။ GTလုံးဝပျောက်နေသော intervalsများကို ဒီepisodeသတ်မှတ်ပုံမှာ မထည့်ထားပါဘူး။</p></section>
    <section><h2>နောက်တစ်ဆင့်</h2>
    <p><b>ယခု YOLO Neckကို unfreeze မလုပ်သေးပါဘူး။</b> Compact visual headက consistent tracking benefit မပြသေးတဲ့အတွက် detectorကိုပါပြောင်းပြီး ပိုကောင်းမယ်လို့ မယူဆသင့်သေးပါဘူး။</p>
    <p>နောက်စမ်းသင့်တာက <b>actual lost-track rollout cases</b> ကို GTဖြင့်offline auditလုပ်ပြီး same-person / different-person / no-match situations ခွဲစုခြင်းပါ။ Simulated-gap residual labelsနှင့် real-rollout labels ကွာခြားမှုကို အရင်တိုင်းသင့်ပါတယ်။ ထို့နောက် matching/abstention objectiveကို စမ်းသင့်ပါတယ်။ 320→640 detector coverageကိုလည်း trackerမပြောင်းဘဲ သီးခြားစစ်နိုင်ပါတယ်။ ဒီနောက်ဆက် experimentsတွေကို ယခု runပြီးသားလို့ မဆိုပါဘူး။</p></section>
    <section><h2>ဆရာကို ပြောရန် လွယ်သော Korean script</h2>
    <p lang="ko">이번에는 YOLO를 고정한 상태에서 두 가지 작은 residual 모델을 비교했습니다. 하나는 위치와 속도 같은18개 정보만 사용하고, 다른 하나는 YOLO의 시각 특징도 함께 사용합니다. 파라미터 수를 각각1,170개와7,698개로 줄이고, 세 개의 seed와 early stopping으로 학습했습니다. 검증에서는 일부 개선이 있었지만, 평가 장면에서는 IDF1이 거의 같거나 조금 낮았고, ID switch는 기준14개에서 평균15.33개로 늘었습니다. 그래서 작은 모델만으로 ID 유지 문제가 해결됐다고 말하기는 어렵습니다. 다음에는 YOLO를 바로 다시 학습하기보다, 실제 lost-track 사례와 매칭을 보류해야 하는 사례를 먼저 분석하겠습니다.</p>
    <p>“YOLOကို freezeထားပြီး context-onlyနဲ့ visual+context modelနှစ်မျိုးကို သေးငယ်သော headsဖြင့် စမ်းထားပါတယ်။ Validationမှာ တိုးတက်မှုတချို့ရှိပေမယ့် evaluationမှာ ID continuity မတိုးတက်ပါဘူး။ ဒါကြောင့် epochsတိုးခြင်း/YOLOပြန်trainခြင်းထက် actual lost-track dataနှင့် ချိတ်သင့်/မသင့်ဆုံးဖြတ်မှုကို အရင်စစ်ပါမယ်။”</p></section>
    <small>All scenes previously examined; exploratory development results,3seeds, no independent generalization/significance claim. Same625-frame320-resolution protocol; do not directly compare to earlier640-resolution2652-frame scores. Ultralytics detector/native features; custom small heads and integration; own KF/Hungarian. Models reconstruct from the pinned frozen warm detector plus saved small-head checkpoints.</small>
    </main></html>'''
    (c.OUT / 'report_my.html').write_text(doc)
    c.save(c.OUT / 'delivery_checks.json', dict(checks=checks,
           code_sha256={p.name: c.digest(p) for p in c.HERE.glob('*.py')},
           artifacts={p.name: c.digest(p) for p in c.OUT.iterdir() if p.is_file() and p.name != 'delivery_checks.json'}))
    print(c.OUT / 'report_my.html', flush=True)


if __name__ == '__main__':
    main()
