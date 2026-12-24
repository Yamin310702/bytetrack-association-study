"""Measured figures, a real result clip, and a self-contained Burmese report."""
import base64
import csv
import html
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/shared_yolo_matplotlib')
import common as a
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return list(csv.DictReader(path.open()))


LABELS = dict(pretrained_KF='Pretrained\n+ KF', frozen_MLP='Frozen YOLO\n+ MLP',
              detector_only_KF='Detector-only\n+ KF', joint_KF='Joint YOLO\n+ KF',
              joint_MLP='Joint YOLO\n+ MLP', joint_lost_only_MLP='Joint lost-only\nMLP (post-hoc)')
COLORS = ['#75869b', '#8673d3', '#efad52', '#148e85', '#d3617d', '#4b89c7']


def image_tag(path):
    return '<img src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '" alt="Measured experiment figure">'


def plots(combined):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    labels = [LABELS[r['variant']] for r in combined]
    for ax, metric in zip(axs, ['IDF1', 'HOTA', 'IDSW']):
        values = [float(r[metric]) for r in combined]
        bars = ax.bar(labels, values, color=COLORS[:len(values)])
        ax.bar_label(bars, fmt='%.2f' if metric != 'IDSW' else '%d', padding=3, fontsize=8)
        ax.set_ylim(0, max(values) * 1.23)
        ax.set_title(metric + (' (lower is better)' if metric == 'IDSW' else ' (higher is better)'))
        ax.tick_params(axis='x', labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('YOLOv8n shared-motion experiment | 625 frames, 320 resolution, 1 seed', fontsize=15)
    fig.savefig(a.OUT / 'tracking_comparison.png', dpi=170, facecolor='white')
    plt.close(fig)
    geometry = read(a.OUT / 'runtime_geometry_summary.csv')[1:]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), layout='constrained')
    x = np.arange(len(geometry))
    for shift, key, color, label in [(-.18, 'kalman_RMSE', '#148e85', 'Original Kalman centre'),
                                      (.18, 'neural_RMSE', '#d3617d', 'Learned motion centre')]:
        bars = axs[0].bar(x + shift, [float(r[key]) for r in geometry], .35, color=color, label=label)
        axs[0].bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    axs[0].set_xticks(x, [f"Elapsed {r['elapsed']}\nn={r['objects']}" for r in geometry])
    axs[0].set_ylim(0, .29)
    axs[0].set_ylabel('Conditional normalized endpoint RMSE')
    axs[0].set_title('Most queries are elapsed1: MLP damages them')
    axs[0].legend(fontsize=8)
    val = [q for q in read(a.OUT / 'validation_gap_metrics.csv') if q['gap'] == 'ALL']
    names = ['Zero motion', 'Initial random\nMLP', 'Trained frozen\nMLP', 'Detector-only\nuntrained MLP', 'Trained joint\nMLP']
    values = [float(val[0]['zero_RMSE'])] + [float(r['normalized_endpoint_RMSE']) for r in val]
    bars = axs[1].bar(names, values, color=['#b9c1ca', '#8673d3', '#685ab1', '#efad52', '#148e85'])
    axs[1].bar_label(bars, fmt='%.4f', padding=3, fontsize=8)
    axs[1].set_ylim(0, .76)
    axs[1].tick_params(axis='x', labelsize=7)
    axs[1].set_title('Validation: beating zero is not proof of learning')
    axs[1].set_ylabel('Normalized endpoint RMSE (lower is better)')
    fig.savefig(a.OUT / 'mechanism_diagnostics.png', dpi=170, facecolor='white')
    plt.close(fig)


def media():
    switches = read(a.OUT / 'IDSW_events.csv')
    reference = {(q['sequence'], q['frame'], q['gt_id']) for q in switches if q['variant'] == 'joint_KF'}
    cases = [q for q in switches if q['variant'] == 'joint_MLP' and
             (q['sequence'], q['frame'], q['gt_id']) not in reference and q['matched_output_gap'] == '0']
    case = cases[0]
    scene, frame, gid = case['sequence'], int(case['frame']), int(case['gt_id'])
    info = json.loads(a.SPLIT.read_text())[scene]
    gt = np.loadtxt(a.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
    predictions = {name: np.loadtxt(a.OUT / 'MOT17/trackers' / name / 'data' / (scene + '.txt'), delimiter=',', ndmin=2)
                   for name in ['joint_KF', 'joint_MLP']}
    # Use evaluated CLEAR matches, not guessed nearest-box labels, in the video.
    loader = a.module('shared_yolo_video_eval_loader', a.ROOT / 'stage2_score_experiment/run.py')
    dataset_class, metrics = loader.evaluator_modules(a.ROOT / 'custom_opencv_tracker/full_video_study/vendor')
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(a.ROOT / 'detector_pipeline_swap/results/common_gt'),
               TRACKERS_FOLDER=str(a.OUT / 'MOT17/trackers'),
               TRACKERS_TO_EVAL=list(predictions), BENCHMARK='MOT17', SPLIT_TO_EVAL='train',
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={scene: info['validation_frames']})
    dataset = dataset_class(cfg)
    target_matches = {}
    for name in predictions:
        hits = {}
        def observe(f, t, g, v, switched):
            if int(g) == gid:
                hits[int(f)] = int(t)
        metrics[0].observe_match = observe
        data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name, scene), 'pedestrian')
        metrics[0].eval_sequence(data)
        target_matches[name] = hits
    width, height, header = 640, 360, 64
    def draw(f):
        original = info['first_original_frame'] + f - 1
        source = cv2.imread(str(a.DATA / scene / 'img1' / f'{original:06d}.jpg'))
        panels = []
        for name in ['joint_KF', 'joint_MLP']:
            panel = np.zeros((height + header, width, 3), np.uint8)
            panel[header:] = cv2.resize(source, (width, height))
            sx, sy = width / source.shape[1], height / source.shape[0]
            cv2.putText(panel, f'{name} | original frame {original}', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .56, (245, 245, 245), 1, cv2.LINE_AA)
            matched = target_matches[name].get(f)
            label = f'GT{gid} -> T{matched} (CLEAR match)' if matched is not None else f'GT{gid}: no CLEAR match'
            cv2.putText(panel, label, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 255, 255), 1, cv2.LINE_AA)
            for r in predictions[name][predictions[name][:, 0] == f]:
                tid = int(r[1])
                x, y, w, h = r[2:6]
                p = (round(x * sx), round(y * sy) + header)
                z = (round((x + w) * sx), round((y + h) * sy) + header)
                color = (int(90 + (tid * 41) % 150), int(90 + (tid * 67) % 150), int(90 + (tid * 97) % 150))
                cv2.rectangle(panel, p, z, color, 1)
                cv2.putText(panel, f'T{tid}', (p[0], max(header + 12, p[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
            target = gt[(gt[:, 0] == f) & (gt[:, 1] == gid)]
            if len(target):
                x, y, w, h = target[0, 2:6]
                p, z = (round(x * sx), round(y * sy) + header), (round((x + w) * sx), round((y + h) * sy) + header)
                cv2.rectangle(panel, p, z, (0, 255, 255), 2)
                cv2.putText(panel, f'GT{gid} reference', (max(0, p[0] - 12), min(height + header - 10, z[1] + 15)), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)
        return np.concatenate(panels, axis=1)
    video = a.OUT / 'failure_case_joint_KF_vs_MLP.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (width * 2, height + header))
    assert writer.isOpened()
    first, last = max(1, frame - 20), min(info['validation_frames'], frame + 20)
    for f in range(first, last + 1):
        writer.write(draw(f))
    writer.release()
    cv2.imwrite(str(a.OUT / 'failure_case.jpg'), np.concatenate((draw(frame - 1), draw(frame)), axis=0))
    capture = cv2.VideoCapture(str(video))
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    assert decoded == last - first + 1
    a.write(a.OUT / 'failure_case_CLEAR_matches.csv', [dict(variant=name, frame=f, target_GT=gid,
            matched_track_id=target_matches[name].get(f, ''))
            for name in predictions for f in range(first, last + 1)])
    a.save(a.OUT / 'video_provenance.json', dict(case=case, local_frames=[first, last],
           playback_fps=10, source_fps=info['fps'], decoded_frames=decoded,
           original_frame_at_switch=int(case['original_frame']),
           note='Real model outputs, same joint detections, no synthetic tracking. Yellow GT drawn offline only. IDs are compared within each pane, not by raw numbers across variants.',
           video_sha256=a.digest(video)))
    return case


def table(rows):
    keys = ['variant', 'IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']
    result = '<table><tr>' + ''.join('<th>' + k + '</th>' for k in keys) + '</tr>'
    for r in rows:
        result += '<tr>'
        for k in keys:
            value = f'{float(r[k]):.3f}' if k in ['IDF1', 'HOTA'] else r[k]
            if k == 'variant':
                value = str(value).replace('_', ' ') + (' †' if r[k] == 'joint_lost_only_MLP' else '')
            result += '<td>' + html.escape(str(value)) + '</td>'
        result += '</tr>'
    return result + '</table>'


def main():
    primary = read(a.OUT / 'combined_metrics.csv')
    diagnostic = read(a.OUT / 'posthoc_combined_metrics.csv')
    combined = primary + diagnostic
    plots(combined)
    case = media()
    by = {r['variant']: r for r in combined}
    kf, mlp, lost = by['joint_KF'], by['joint_MLP'], by['joint_lost_only_MLP']
    delta_idf1 = float(mlp['IDF1']) - float(kf['IDF1'])
    delta_hota = float(mlp['HOTA']) - float(kf['HOTA'])
    decomp = [r for r in read(a.OUT / 'FN_decomposition.csv') if r['variant'] == 'joint_KF']
    missing = sum(int(r['FN_no_suitable_detection']) for r in decomp)
    supported = sum(int(r['FN_detection_present']) for r in decomp)
    geometry = read(a.OUT / 'runtime_geometry_summary.csv')
    conditional = geometry[0]
    posthoc_text = f"Lost-only diagnostic: IDF1 {float(lost['IDF1']):.3f}, HOTA {float(lost['HOTA']):.3f}, IDSW {lost['IDSW']}."
    doc = f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>YOLOv8n Shared Motion — Expanded Experiment</title><style>
    body{{margin:0;background:#f2f5f9;color:#243246;font:17px/1.95 "Myanmar Text","Noto Sans Myanmar",sans-serif}}main{{max-width:1180px;margin:auto;padding:35px 24px}}
    section{{background:white;border-radius:18px;padding:24px 30px;margin:22px 0}}h1{{font-size:29px;line-height:1.5}}h2{{font-size:22px;color:#5544a8}}
    table{{border-collapse:collapse;width:100%;font:15px/1.8 sans-serif}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #dfe5ee}}th{{background:#f1edfa}}img,video{{max-width:100%;height:auto}}
    .note{{border-left:5px solid #dd9a39;padding:14px 20px;background:#fffaed}}.good{{border-left:5px solid #128c80;padding:14px 20px;background:#edf8f4}}code{{background:#edf0f6;padding:3px 6px}}
    a{{color:#5544a8}}small{{color:#5f6f80}}@media print{{section{{break-inside:avoid}}body{{background:white}}main{{padding:0}}video{{display:none}}}}
    </style><main><small>2026-12-01 · YOLOv8n shared-feature experiment v2 · real training and full-window tracking</small>
    <h1>Backpropagation အလုပ်လုပ်ပြီ။ လက်ရှိ Motion MLP က tracking ကိုတော့ မတိုးတက်စေသေးပါဘူး။</h1>
    <p>ဆရာ့အကြံပြုချက်အတိုင်း YOLOv8n Backbone/Neck ကို detection နှင့် ကိုယ်ပိုင် Motion MLP နှစ်ခုလုံး မျှသုံးပြီး train လုပ်ခဲ့ပါတယ်။ ဒီအကြိမ်မှာ single-pair smoke test ကိုကျော်ပြီး <b>training ၃ မျိုးနှင့် tracking system ၅ မျိုး</b> ကို တူညီသော setup မှာ စမ်းပြီးပါပြီ။</p>
    <section><h2>၁။ ဘာတွေစမ်းခဲ့သလဲ?</h2>
    <ul><li>Train scenes: MOT17-04, 05, 11 — frame pairs 72 ခု၊ လူ transition <b>1,146 ခု</b>။</li>
    <li>Validation scenes: MOT17-09, 13 — pairs 24 ခု၊ transition <b>282 ခု</b>။</li>
    <li>Evaluation scenes: MOT17-02 နှင့် 10 — အရင်သတ်မှတ်ထားသော second-half windows အပြည့် <b>299 + 326 = 625 frames</b>။ ၇ scene စလုံး သို့မဟုတ် dataset တစ်ခုလုံး မဟုတ်ပါဘူး။</li>
    <li>Resolution 320×320၊ seed တစ်ခု၊ 6 epochs၊ model တစ်မျိုးစီ optimizer updates 432 ကြိမ်။ Detection/MLP learning rates = 0.00001/0.0001။</li>
    <li>Gap 1, 2, 4, 8 frames၊ training previous box noise 3%၊ joint loss <code>L_det + 100 × L_motion</code>။ λ=100 ကို ယခု validation/evaluation မကြည့်မီ ပထမ training-gradient audit အခြေခံ၍ ကြိုသတ်မှတ်ထားပါတယ်။ အကောင်းဆုံး weight လို့ မဆိုပါဘူး။</li>
    <li>Checkpoint က model အားလုံးရဲ့ နောက်ဆုံး epoch6 ဖြစ်ပါတယ်။ Evaluation score ကြည့်ပြီး epoch/seed မရွေးထားပါဘူး။</li></ul>
    <p class="note">Scene ခွဲထားပေမယ့် ဒီ scene တွေကို ယခင် research မှာလည်း လေ့လာပြီးသားပါ။ ထို့ကြောင့် single-seed development experiment လို့သာ သတ်မှတ်ထားပါတယ်။ အရင် 640-resolution / 2652-frame results နဲ့ ဒီ absolute scores ကို တိုက်ရိုက်မနှိုင်းရပါဘူး။</p></section>
    <section><h2>၂။ Model နှင့် backpropagation</h2>
    <p>Previous/current images → shared YOLOv8n → Detection Head နှင့် Motion MLP။ P3 feature maps မှ previous-box ပတ်လည် 2× region ကို ပုံနှစ်ပုံလုံးမှာ sample လုပ်ပြီး <code>1733 → 128 ReLU → 64 ReLU → 2 Linear</code> MLP ထဲ ထည့်ပါတယ်။ ကိုယ်ပိုင် motion head မှာ parameter 230,338 ခု ရှိပါတယ်။ Output က displacement ဖြစ်ပြီး velocity ကို elapsed time ဖြင့် ပြန်တွက်ပါတယ်။</p>
    <p>Frozen arm မှာ MLP သာ train လုပ်ပါတယ်။ Detector-only arm မှာ YOLO ကို detection loss ဖြင့်သာ train လုပ်ပြီး MLP ကို မသင်ပါဘူး။ Joint arm မှာ shared YOLO နှင့် heads နှစ်ခုလုံးကို train လုပ်ပါတယ်။ Weight audit ဖြင့် frozen YOLO လုံးဝမပြောင်းကြောင်း၊ detector-only ရဲ့ MLP မပြောင်းကြောင်းနှင့် joint ရဲ့ modules လေးအုပ်စုလုံး ပြောင်းကြောင်း စစ်ပြီးပါပြီ။</p>
    <p>Inference မှာ network က <b>past track box၊ last-seen time၊ past/current YOLO features</b> ပဲ သုံးပါတယ်။ Current GT box/ID မပေးပါဘူး။ Kalman/Hungarian က training graph အပြင်မှာ ရှိပါတယ်။</p></section>
    <section><h2>၃။ Tracking ရလဒ်အားလုံး</h2>{table(combined)}
    <p>† Lost-only row က အောက်မှာရှင်းပြထားသည့် <b>ရလဒ်ကြည့်ပြီးမှ စမ်းသော diagnostic</b> ဖြစ်ပါတယ်။ မူလကြိုသတ်မှတ်ထားသော systems ၅ မျိုးနဲ့ ခွဲထားပါတယ်။</p>
    {image_tag(a.OUT / 'tracking_comparison.png')}
    <p class="note"><b>အဓိက controlled comparison:</b> Joint KF နှင့် Joint MLP မှာ detections တူတူပါ။ Matching center ကို MLP နဲ့ ပြောင်းလိုက်တဲ့အခါ IDF1 <b>{delta_idf1:+.3f}</b> points၊ HOTA <b>{delta_hota:+.3f}</b> points ကျပြီး IDSW <b>{kf['IDSW']} → {mlp['IDSW']}</b> တက်ပါတယ်။ ထို့ကြောင့် ဒီ head ကို လက်ရှိပုံစံအတိုင်း default မသုံးသင့်သေးပါဘူး။</p>
    <p>Pretrained baseline မှာ IDSW 5 ခုပဲရှိတာကို အကောင်းဆုံးလို့ မယူရပါဘူး။ FN 13,581 ခုအထိများပြီး လူတွေ အများကြီး မထွက်လာတာကြောင့်လည်း ID switch ဖြစ်စရာ အခွင့်အရေး နည်းနေပါတယ်။ Detector fine-tuning နောက်ပိုင်း IDF1/HOTA တိုးတက်သည့် အပိုင်းရှိပေမယ့် FP/Frag လည်း တက်လာပါတယ်။</p></section>
    <section><h2>၄။ MLP က ဘယ်နေရာမှာ ထိခိုက်စေသလဲ?</h2>
    <p>Joint MLP rollout ကို ထပ် replay လုပ်ပြီး outputs အားလုံး အတိအကျတူကြောင်း စစ်ထားပါတယ်။ အရင် box ရဲ့ GT owner ကို တစ်ဦးတည်း သတ်မှတ်နိုင်ပြီး current GT လည်းရှိတဲ့ runtime queries <b>{conditional['objects']} ခု</b> မှာ၊ တူညီသော tracker state ပေါ်က Kalman center နှင့် neural center ကို နှိုင်းပါတယ်။</p>
    <table><tr><th>နောက်ဆုံးတွေ့ပြီးနောက် elapsed frames</th><th>Queries</th><th>Kalman RMSE</th><th>MLP RMSE</th></tr>''' + ''.join(f"<tr><td>{r['elapsed']}</td><td>{r['objects']}</td><td>{float(r['kalman_RMSE']):.4f}</td><td>{float(r['neural_RMSE']):.4f}</td></tr>" for r in geometry) + f'''</table>
    <p><b>Elapsed1</b> ဆိုတာ အရင် frame မှာ တွေ့ထားပြီး ယခု frame နဲ့ ချိတ်ခြင်းပါ။ Frame တစ်ခု ကွယ်သွားခြင်း မဟုတ်ပါဘူး။ Elapsed2 မှာ ကြားထဲ frame တစ်ခု လွတ်ထားပါတယ်။</p>
    <p>စစ်ဆေးနိုင်သော queries 2,606 ခုထဲမှာ 2,539 ခုက elapsed1 ဖြစ်ပါတယ်။ ဒီအများဆုံးအုပ်စုမှာ MLP က Kalman ထက် ပိုမှားပြီး အလုပ်လုပ်နေသော track ကို ထိခိုက်စေပါတယ်။ Elapsed2–8 မှာ MLP ပိုကောင်းတဲ့ cases ရှိပေမယ့် နမူနာ 67 ခုပဲရှိတာကြောင့် ခိုင်မာတဲ့ generalization claim မလုပ်နိုင်သေးပါဘူး။</p>
    {image_tag(a.OUT / 'mechanism_diagnostics.png')}
    <p>Validation မှာ joint error 0.6380 က zero-motion 0.6538 ထက် နည်းပါတယ်။ ဒါပေမယ့် <b>မသင်ရသေးတဲ့ initial random head 0.6348 ကို မကျော်ပါဘူး</b>။ Detector-only နဲ့ မသင်ရသေးတဲ့ head က 0.6305 ရပါတယ်။ Zero baseline တစ်ခုတည်းကို ကျော်တာနဲ့ motion learning အကျိုးရှိကြောင်း မသက်သေပြနိုင်ပါဘူး။</p>
    <p>Validation cases 282 ခုထဲက 27 ခုမှာ current GT center က သတ်မှတ်ထားသော search region အပြင် ရောက်နေပါတယ်။ Gap8 cases 75 ခုထဲမှာ 26 ခု ဖြစ်ပါတယ်။ Current ROI features ထဲမှာ လက်ရှိလူတည်နေရာ မပါနိုင်တော့တာက long-gap motion learning ရဲ့ ကန့်သတ်ချက်တစ်ခုပါ။ ဒါတစ်ခုတည်းက tracking error အားလုံးရဲ့ အကြောင်းရင်းလို့ မဆိုပါဘူး။</p></section>
    <section><h2>၅။ Active track ကို မပြောင်းဘဲထားရင်?</h2><p>အထက်ပါ gap diagnostic ကို ကြည့်ပြီးနောက် <b>elapsed1 မှာ original Kalman ကိုထား၊ elapsed2–8 မှာသာ အတူတူသော MLP ကိုသုံး</b> သည့် diagnostic ကို ထပ်စမ်းခဲ့ပါတယ်။ Weight အသစ်မသင်ထားပါဘူး။</p>
    <p class="note">{posthoc_text} <b>Active track မှာပါ MLP သုံးတာထက် ပိုကောင်းပေမယ့် Joint KF ရဲ့ IDF1 23.051၊ HOTA 24.096၊ IDSW14 ကို မကျော်သေးပါဘူး။</b></p><p>Local center error နည်းသွားတာနဲ့ လူမှန်ကို ID အဟောင်းနဲ့ ချိတ်နိုင်မယ်လို့ မအာမခံပါဘူး။ Rule ကို ယခု evaluation ရလဒ်ကြည့်ပြီးမှ သတ်မှတ်ထားတဲ့အတွက် <b>အသစ်ဖယ်ထားသော split မှာ ထပ်အတည်ပြုဖို့လိုပါတယ်</b>။ ဒီ row ကို independent test success လို့ မခေါ်ပါဘူး။</p></section>
    <section><h2>၆။ FN နှင့် occlusion ပြဿနာ</h2>
    <p>Joint KF ရဲ့ FN {kf['FN']} ခုကို ခွဲကြည့်ရင် <b>{missing:,} ခု ({100 * missing / int(kf['FN']):.1f}%)</b> မှာ post-NMS detection box တစ်ခုမှ GT IoU≥0.5 မရှိပါဘူး။ ကျန် <b>{supported:,} ခု</b> မှာ box ရှိပေမယ့် output match မဖြစ်ပါဘူး။ နောက်ပိုင်းအုပ်စုက threshold၊ confirmation၊ competing detections၊ association နှင့် lifecycle တို့ ပါဝင်နိုင်ပြီး အကုန်လုံးကို matching rule တစ်ခုနဲ့ ပြင်နိုင်မယ်လို့ မဆိုလိုပါဘူး။</p>
    <p>GT visibility&lt;0.3 ဖြစ်ပြီး ပြန်ပေါ်လာသည့် annotated episodes 119 ခု ရှိပါတယ်။ Joint KF မှာ 111 ခုက anchor မှာတောင် output မတွေ့ပါဘူး။ ထို့ကြောင့် ဒီ setup နဲ့ occlusion ID recovery ကောင်းလာကြောင်း သက်သေပြဖို့ eligible cases နည်းလွန်းပါတယ်။ GT visibility episode သတ်မှတ်ပုံမှာ GT လုံးဝပျောက်နေသော intervals မပါပါဘူး။</p></section>
    <section><h2>၇။ တကယ့် failure case ပုံနှင့် video</h2>
    <p>{case['sequence']}၊ original frame {case['original_frame']}၊ GT person {case['gt_id']} မှာ Joint MLP rollout က T{case['previous_track_id']} → T{case['new_track_id']} ပြောင်းသွားပါတယ်။ အဲဒီ GT/frame မှာ Joint KF က IDSW မဖြစ်ပါဘူး။ Detection တူတူဖြစ်လို့ motion/association ပြောင်းလဲမှု၏ rollout outcome ကို မြင်နိုင်ပါတယ်။ သီးခြား frame တစ်ခုတည်းကသာ အကြောင်းရင်းလို့ မဆိုပါဘူး။</p>
    <img src="failure_case.jpg" alt="Consecutive frames, same detections, KF versus MLP"><video controls preload="metadata" src="failure_case_joint_KF_vs_MLP.mp4"></video>
    <p><a href="failure_case_joint_KF_vs_MLP.mp4">Result video ဖွင့်ရန်</a> · Source 30FPS ကို playback 10FPS ဖြင့် နှေးပြထားပါတယ်။ Speed benchmark မဟုတ်ပါဘူး။ အဝါရောင် box က offline GT reference သာဖြစ်ပြီး model input မဟုတ်ပါဘူး။</p></section>
    <section><h2>၈။ ဆရာကို ဘယ်လိုပြောမလဲ?</h2>
    <p lang="ko">교수님께서 제안하신 대로 YOLOv8n의 특징을 검출과 움직임 예측에 함께 사용하는 모델을 구현하고, 실제로 역전파해서 학습했습니다. 세 가지 학습 조건을 같은 데이터 분할에서 비교했습니다. 다만 움직임 MLP를 모든 confirmed track에 적용하면, 같은 detection에서도 IDF1이 23.05에서 20.61로 떨어지고 ID switch가 14개에서 31개로 늘었습니다. 원인을 확인해 보니, 대부분의 바로 다음 프레임에서는 Kalman 예측이 더 정확했고, 일부 가려진 구간에서는 MLP가 더 나았습니다. 그래서 active track은 유지하고 lost track에만 적용하는 추가 진단도 했지만, 이 방식도 Kalman 기준을 넘지는 못했습니다. 이 추가 규칙은 결과를 본 뒤 만든 것이므로 독립적인 검증 결과로 보지는 않겠습니다. 다음에는 Kalman 예측을 완전히 바꾸기보다 작은 보정값을 학습하고, 검출 누락도 따로 확인하겠습니다.</p>
    <p>“Shared YOLO model ကို တည်ဆောက်ပြီး backpropagation နဲ့ တကယ် train လုပ်ထားပါတယ်။ ဒါပေမယ့် MLP ကို track အားလုံးမှာ သုံးလိုက်ရင် matching ပိုမှားပါတယ်။ အများဆုံးဖြစ်တဲ့ next-frame matching မှာ Kalman ပိုကောင်းနေပြီး၊ lost gap တချို့မှာ MLP က အထောက်အကူဖြစ်နိုင်ပါတယ်။ အခုတွေ့ရတဲ့ အကြောင်းရင်းအပေါ် အခြေခံပြီး နောက်စမ်းသပ်မှုကို ကြိုသတ်မှတ်ထားတဲ့ split နဲ့ ပြန်အတည်ပြုပါမယ်။”</p></section>
    <section><h2>၉။ နောက်လုပ်သင့်သည့်အရာ</h2><ol>
    <li><b>Kalman prediction ကို အစားထိုးမယ့်အစား residual correction သင်ပါ။</b> Output ကို zero initialize လုပ်ပြီး အစမှာ baseline အတိအကျဖြစ်စေပါ။ Past velocity၊ gap နှင့် uncertainty ကို input ထည့်ကာ shared-feature motion loss ကို ဆက်သုံးနိုင်ပါတယ်။</li>
    <li><b>Detector recall ကို သီးခြားစစ်ပါ။</b> 320→640 resolution ကို tracker မပြောင်းဘဲ စမ်းပြီး detection coverage နှင့် FN ကို အရင်တိုင်းပါ။ ဒီ task မှာ low detection coverage ကြောင့် ID/occlusion evidence အားနည်းနေပါတယ်။</li>
    <li><b>Long-gap search ကို ပြင်ပါ။</b> Last observed center မှာသာ region ထားခြင်းအစား past motion နဲ့ ခန့်မှန်းထားတဲ့ center ပတ်လည် search / multi-scale features ကို training-only validation ဖြင့် စမ်းပါ။ Current GT crop ကို inference မှာ မသုံးရပါဘူး။</li>
    <li><b>အတည်ပြုချက်အသစ်ကို အရင်သတ်မှတ်ပါ။</b> Post-hoc rule ကို ယခု scene တွေမှာ ထပ်ညှိမနေဘဲ reserved split နှင့် seeds ပိုများများတွင် စစ်ပါ။ Architecture/data ပြဿနာ မရှင်းမချင်း epochs တိုးရုံကို အဖြေမယူပါနဲ့။</li></ol></section>
    <small>ဤအကြိမ်တွင် own KF/Hungarian tracker ကို ဆက်သုံးထားသည်။ Ultralytics pretrained detector/native loss ကိုသုံးပြီး motion network/integration ကို custom code ဖြင့် ထည့်ထားသည်။ MOT non-person/ignore regions အတွက် သီးခြား detection-loss masking မထည့်ရသေးခြင်း၊ teacher-forced/noisy GT past boxes ဖြင့် train လုပ်ပြီး actual tracker past boxes ဖြင့် inference လုပ်ခြင်းနှင့် single-seed scope တို့သည် ကန့်သတ်ချက်များ ဖြစ်သည်။</small></main></html>'''
    (a.OUT / 'report_my.html').write_text(doc)
    delivery = dict(status='completed', primary_systems=5, posthoc_diagnostic_systems=1,
                    train_pairs=72, train_transitions=1146, validation_pairs=24, validation_transitions=282,
                    evaluation_frames=625, epochs_per_arm=6, trained_arms=3,
                    controlled_joint_MLP_minus_KF=dict(IDF1=delta_idf1, HOTA=delta_hota,
                                                      IDSW=int(mlp['IDSW']) - int(kf['IDSW'])),
                    sources={str(p.relative_to(a.HERE)): a.digest(p) for p in a.HERE.glob('*.py')},
                    parent_sources={p.name: a.digest(p) for p in a.PARENT.glob('*.py')},
                    result_sha256={p.name: a.digest(p) for p in a.OUT.iterdir() if p.is_file() and p.name != 'delivery_checks.json'})
    for name in ['adapter_checks', 'inference_checks', 'evaluation_checks', 'checkpoint_checks', 'diagnostic_replay_checks', 'posthoc_evaluation_checks']:
        delivery[name] = json.loads((a.OUT / (name + '.json')).read_text())
    a.save(a.OUT / 'delivery_checks.json', delivery)
    print(a.OUT / 'report_my.html')


if __name__ == '__main__':
    main()
