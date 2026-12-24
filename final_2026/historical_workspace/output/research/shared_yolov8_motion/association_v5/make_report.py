"""Report raw learned signal, validated policy, and newly audited failure mechanisms."""
import base64
import json
import html
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/yolo_association_plots')
import protocol as p
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def embed(path):
    return '<img alt="Measured experiment figure" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '">'


def plots(checks, means):
    references = [checks['original_F1'], checks['fixed_IoU_extra'], checks['validation_selected_heuristic']]
    raw = [next(r for r in means if r['arm'] == arm and r['method'] == 'raw_bias0') for arm in p.ARMS]
    labels = ['Original F1', 'IoU extra\nbias0', 'Selected IoU\nbias0.1', 'Geometry NN\nraw bias0', 'Visual NN\nraw bias0']
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.7), layout='constrained')
    for ax, key in zip(axes, ['IDF1', 'HOTA', 'IDSW', 'FP']):
        values = [r[key] for r in references] + [float(r[key + '_mean']) for r in raw]
        std = [0.] * 3 + [float(r[key + '_std']) for r in raw]
        bars = ax.bar(labels, values, yerr=std, capsize=3, color=['#8593a4', '#eda851', '#d47c3b', '#7862c4', '#148f83'])
        ax.bar_label(bars, fmt='%.2f', padding=8, fontsize=8)
        ax.set_ylim(0, max(v + e for v, e in zip(values, std)) * 1.25)
        ax.set_title(key + (' (lower better)' if key in ['FP', 'IDSW'] else ' (higher better)'))
        ax.tick_params(axis='x', labelsize=7)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('625-frame evaluation | NN raw results are diagnostics, not validation-selected deployment', fontsize=13)
    fig.savefig(p.OUT / 'comparison.png', dpi=170, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), layout='constrained')
    for ax, arm in zip(axes, p.ARMS):
        for seed in p.SEEDS:
            rows = p.read(p.OUT / 'models' / f'{arm}_s{seed}/epochs.csv')
            summary = json.loads((p.OUT / 'models' / f'{arm}_s{seed}/summary.json').read_text())
            x, y = [int(r['epoch']) for r in rows], [float(r['validation_loss']) for r in rows]
            ax.plot(x, y, label=f'Seed{str(seed)[-2:]}')
            k = summary['selected_epoch']; ax.scatter(k, y[k], marker='D', s=40)
        ax.axhline(float(rows[0]['validation_loss']), color='#657487', ls='--', label='Zero heads / IoU prior')
        ax.set_title(arm + ': 33 validation query groups')
        ax.set_xlabel('Epoch (diamond = selected checkpoint)')
        ax.set_ylabel('Masked listwise validation loss')
        ax.legend(fontsize=8)
    fig.savefig(p.OUT / 'learning.png', dpi=170, facecolor='white')
    plt.close(fig)


def video():
    # First configured seed, not the best evaluation seed.
    neural, control = 'geometry_s20261201_b000', 'IoU_b000'
    matches = p.read(p.OUT / 'tracking/evaluation/CLEAR_matches.csv')
    nn = {(r['sequence'], r['frame'], r['gt_id']): r for r in matches if r['variant'] == neural}
    good = [r for r in matches if r['variant'] == control and r['IDSW'] == 'True'
            and (r['sequence'], r['frame'], r['gt_id']) in nn
            and nn[r['sequence'], r['frame'], r['gt_id']]['IDSW'] == 'False']
    good.sort(key=lambda r: (r['sequence'], int(r['frame']), int(r['gt_id'])))
    case = good[0]
    scene, frame, gid = case['sequence'], int(case['frame']), int(case['gt_id'])
    info = json.loads(p.SPLIT.read_text())[scene]
    first, last = max(1, frame - 20), min(info['validation_frames'], frame + 20)
    predictions = {name: np.loadtxt(p.OUT / 'tracking/evaluation/MOT17/trackers' / name / 'data' / (scene + '.txt'), delimiter=',', ndmin=2)
                   for name in [control, neural]}
    hits = {(r['variant'], int(r['frame'])): r['track_id'] for r in matches
            if r['sequence'] == scene and int(r['gt_id']) == gid and r['variant'] in predictions}
    gt = np.loadtxt(p.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
    target = gt[(gt[:, 0] >= first) & (gt[:, 0] <= last) & (gt[:, 1] == gid)]
    center = np.median(target[:, 2:4] + target[:, 4:6] / 2, 0)
    crop_w, crop_h = 960, 540
    crop_x = int(np.clip(center[0] - crop_w / 2, 0, info['width'] - crop_w))
    crop_y = int(np.clip(center[1] - crop_h / 2, 0, info['height'] - crop_h))
    width, height, head = 640, 360, 68
    def draw(f):
        original = info['first_original_frame'] + f - 1
        image = cv2.imread(str(p.DATA / scene / 'img1' / f'{original:06d}.jpg'))
        panels = []
        for name in predictions:
            panel = np.zeros((height + head, width, 3), np.uint8)
            panel[head:] = cv2.resize(image[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w], (width, height))
            title = 'IoU extra: bias0' if name == control else 'Geometry NN: raw bias0, seed01'
            cv2.putText(panel, f'{title} | frame{original}', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
            tid = hits.get((name, f), '')
            old_frames = [q for n, q in hits if n == name and q < f]
            old = hits[name, max(old_frames)] if old_frames else ''
            label = f'GT{gid} -> T{tid} (CLEAR)' if tid else f'GT{gid}: no CLEAR match'
            if old and old != tid:
                label += f' | last T{old}'
            cv2.putText(panel, label, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1, cv2.LINE_AA)
            sx, sy = width / crop_w, height / crop_h
            for r in predictions[name][predictions[name][:, 0] == f]:
                t = int(r[1]); x, y, w, h = r[2:6]
                a, z = (round((x - crop_x) * sx), round((y - crop_y) * sy) + head), (round((x + w - crop_x) * sx), round((y + h - crop_y) * sy) + head)
                color = (80 + t * 41 % 160, 80 + t * 67 % 160, 80 + t * 97 % 160)
                cv2.rectangle(panel, a, z, color, 1)
                cv2.putText(panel, f'T{t}', (a[0], max(head + 12, a[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            row = gt[(gt[:, 0] == f) & (gt[:, 1] == gid)]
            if len(row):
                x, y, w, h = row[0, 2:6]
                cv2.rectangle(panel, (round((x - crop_x) * sx), round((y - crop_y) * sy) + head),
                              (round((x + w - crop_x) * sx), round((y + h - crop_y) * sy) + head), (0, 255, 255), 2)
            panels.append(panel)
        return np.concatenate(panels, 1)
    path = p.OUT / 'IoU_vs_raw_geometry_NN.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (width * 2, height + head))
    assert writer.isOpened()
    for f in range(first, last + 1):
        writer.write(draw(f))
    writer.release()
    cv2.imwrite(str(p.OUT / 'example.jpg'), np.concatenate((draw(max(1, frame - 1)), draw(frame)), 0))
    capture = cv2.VideoCapture(str(path)); decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release(); assert decoded == last - first + 1
    p.save(p.OUT / 'video_provenance.json', dict(case=case, neural_method=neural,
           source_fps=30, playback_fps=10, decoded_frames=decoded,
           crop_xywh=[crop_x, crop_y, crop_w, crop_h], raw_model_not_validation_selected=True,
           first_seed_not_best_seed_selection=True, qualitative_case_posthoc=True,
           note='First comparable IoU-only switch without NN switch in same GT/frame, first configured seed. Raw diagnostic only; no single-update causal proof. GT used for offline crop/annotation only.',
           sha256=p.digest(path)))
    return case


def main():
    checks = json.loads((p.OUT / 'checks.json').read_text())
    means = p.read(p.OUT / 'mean_metrics.csv')
    plots(checks, means)
    case = video()
    raw_geo = next(q for q in means if q['arm'] == 'geometry' and q['method'] == 'raw_bias0')
    fixed = checks['fixed_IoU_extra']
    duplicate = json.loads((p.OUT / 'claimed_person_checks.json').read_text())
    extras = p.read(p.OUT / 'extra_match_summary.csv')
    prior_extra = next(q for q in extras if q['variant'] == 'IoU_b000')
    summary_rows = [dict(label='Original F1', **checks['original_F1']),
                    dict(label='IoU extra, bias0', **fixed),
                    dict(label='Validation-selected IoU, bias0.1', **checks['validation_selected_heuristic'])]
    for arm in p.ARMS:
        m = next(q for q in means if q['arm'] == arm and q['method'] == 'raw_bias0')
        summary_rows.append(dict(label=arm + ' NN raw bias0:3seed mean',
                                **{k: float(m[k + '_mean']) for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']}))
    table = '<table><tr><th>Method</th><th>IDF1↑</th><th>HOTA↑</th><th>IDSW↓</th><th>FP↓</th><th>FN↓</th><th>Frag↓</th></tr>'
    for r in summary_rows:
        table += '<tr><td>' + html.escape(r['label']) + '</td>' + ''.join(f'<td>{r[k]:.3f}</td>' for k in ['IDF1', 'HOTA', 'IDSW', 'FP', 'FN', 'Frag']) + '</tr>'
    table += '</table>'
    status = checks['actual_query_status_counts']
    examples = json.loads((p.OUT / 'validation_score_examples.json').read_text())
    example = next((q for q in examples if q['arm'] == 'geometry' and q['seed'] == p.SEEDS[0]
                    and q['outcome'] == 'correct_no_match' and q['prior_outcome'] != 'correct_no_match'), None)
    example_html = ''
    if example:
        example_html = f"<p>Validation group{example['group_id']}၊ {example['scene']} frame{example['frame']} မှာ priorက known-other-person candidateကို ရွေးခဲ့ပေမယ့် NNက no-match ရွေးပါတယ်။ No-match score = {example['no_match_score']:.3f}။</p><table><tr><th>Candidate</th><th>GT label</th><th>IoU prior score</th><th>Learned residual</th><th>Final score</th></tr>"
        for r in example['candidates']:
            label = {1: 'Same person', 0: 'Other person', -1: 'Unknown'}[r['label']]
            example_html += f"<tr><td>{r['index']}</td><td>{label}</td><td>{r['prior_score']:.3f}</td><td>{r['residual']:.3f}</td><td>{r['final_score']:.3f}</td></tr>"
        example_html += '</table><p>ဒါက single-query validation exampleသာ ဖြစ်ပါတယ်။ Global Hungarian competitionနှင့် full tracking resultကို ကိုယ်စားမပြုပါဘူး။</p>'
    data = checks['collection']['summary']
    doc = f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Real lost-track matching / no-match experiment</title><style>
    body{{margin:0;background:#f2f5f9;color:#243246;font:17px/1.95 "Myanmar Text","Noto Sans Myanmar",sans-serif}}main{{max-width:1220px;margin:auto;padding:32px 24px}}
    section{{background:white;border-radius:18px;margin:22px 0;padding:25px 30px}}h1{{font-size:29px;line-height:1.5}}h2{{font-size:23px;color:#5544a8}}img,video{{max-width:100%;height:auto}}
    table{{border-collapse:collapse;width:100%;font:14px/1.8 sans-serif}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #e3e9f0}}th{{background:#f1edfa}}a{{color:#5544a8}}
    .note{{border-left:5px solid #d99c42;background:#fff9ec;padding:15px 20px}}.eq{{background:#eaf6f2;border-radius:12px;padding:18px 22px;font:18px/1.8 monospace}}small{{color:#627485}}@media print{{section{{break-inside:avoid}}body{{background:white}}video{{display:none}}}}</style>
    <main><small>2026-12-01 · Association v5 · actual lost-track queries · frozen YOLOv8n320</small>
    <h1>တကယ့် lost-track cases မှ candidate ရွေးခြင်းနှင့် no-match ကို သင်ယူခြင်း</h1>
    <p>ဒီတစ်ကြိမ်မှာ centerဘယ်လောက်ပြင်မလဲဆိုတာ မသင်တော့ဘဲ <b>ဘယ် detectionက sourceလူနဲ့တူသလဲ၊ မချိတ်ဘဲထားသင့်သလား</b> ဆိုတဲ့ scoreကို သင်ပါတယ်။ Fixed IoU-extra controlနဲ့ နှိုင်းရင် raw geometry NNမှာ learning signalရှိပါတယ်။ ဒါပေမယ့် မူလF1ထက် FPများနေသေးပြီး validationက NNကို မရွေးခဲ့ပါဘူး။</p>
    <section><h2>၁။ Experiment design နှင့် မပြောင်းထားသည့်အရာ</h2>
    <p>YOLOv8n weightsကို freezeထားပါတယ်။ Kalman stateက frameတိုင်း predict/update ဆက်လုပ်ပြီး equationsကို မပြောင်းပါဘူး။ မူလ high/low/confirmation matching၊ threshold၊ lifecycleတို့ကို ထိန်းထားပါတယ်။ အဲဒီstagesပြီးနောက် ကျန်သော previously-lost confirmed tracksအတွက်သာ late extra recovery ထည့်ပါတယ်။</p>
    <p>Source trackမှာ past observations≥2၊ elapsed2–8frames ရှိရပါမယ်။ မသုံးရသေးသော detections score≥0.1ထဲမှ normalizeddistance≤2၊ size ratios0.25–4 အတွင်းရှိသော candidatesကိုပဲ စမ်းပါတယ်။ မူလ stagesက အသုံးပြုပြီးသော detectionကို မယူပါဘူး။</p>
    <p>Controlsက <b>မူလF1</b> နှင့် <b>IoU-extra</b> ဖြစ်ပါတယ်။ IoU-extraနှင့် NNတို့မှာ pool၊ assignmentနှင့် unmatched option တူပါတယ်။ Recovery scopeပိုချဲ့ခြင်းနဲ့ NNသင်ယူခြင်းကို ခွဲတိုင်းနိုင်ဖို့ပါ။</p></section>
    <section><h2>၂။ Actual rollout data ကို အရင်စစ်ခြင်း</h2>
    <p>Train scenes04/05/11၊ validation09/13၏ ပထမပိုင်းများကို မူလF1နှင့် IoU-extra policyနှစ်ခုဖြင့် တကယ် runပြီး queriesစုပါတယ်။ Synthetic detection dropouts မသုံးပါဘူး။ Scene rolloutပြီးမှ GTဖြင့် labelsထည့်ပါတယ်။</p>
    <p>Raw queries <b>{checks['collection']['raw_actual_queries']:,}</b> ခု ရပေမယ့် labelရှင်းသည့် uniquegroupsက train<b>116</b>၊ validation<b>33</b> ခုသာ ရပါတယ်။ Trainမှာ positive83၊ verified no-match33၊ source GT identities33ခု ဖြစ်ပါတယ်။ Validationမှာ positive20၊ no-match13ပါ။</p>
    <table><tr><th>Raw query status, policiesနှစ်ခု ပေါင်းထားခြင်း</th><th>Count</th></tr>
    <tr><td>Unused/broad-gate candidates မရှိ</td><td>{status['no_candidates']}</td></tr><tr><td>Source GT owner မရှင်း</td><td>{status['source_unknown']}</td></tr><tr><td>Source last2 owners မတူ</td><td>{status['source_conflict']}</td></tr>
    <tr><td>Negativeတချို့/unknownသာရှိ၍ no-match မသေချာ</td><td>{status['partial_negative_or_unknown']}</td></tr><tr><td>Same-person positive ပါ</td><td>{status['positive_partial'] + status['positive_complete']}</td></tr><tr><td>Verified no-match</td><td>{status['verified_no_match']}</td></tr></table>
    <p>No-candidate ဆိုတာ detectorboxလုံးဝမရှိခြင်းတစ်ခုတည်း မဟုတ်ပါဘူး။ မူလstageကယူပြီးသားဖြစ်ခြင်း၊ broad gateအပြင်ရောက်ခြင်းလည်း ပါနိုင်ပါတယ်။ Rawqueriesက distinctလူ/independentepisodes မဟုတ်ဘဲ policiesနှစ်ခု၏ repeatedcontextsများပါပါတယ်။</p>
    <p>Candidateက validGTတစ်ဦးတည်းနဲ့IoU≥0.5ရှိရင် sameGT=positive၊ otherGT=negativeဖြစ်ပါတယ်။ Unknown/ignore/ambiguousကို negativeအဖြစ် မခန့်မှန်းပါဘူး။ Train candidate slots634ခုထဲက288ခု unknownဖြစ်ပြီး training lossမှ maskထားပါတယ်။ Runtimeမှာတော့ unknownဖြစ်ကြောင်း GTမရှိလို့ အဲဒီcandidatesတွေက ဆက်ပြိုင်နိုင်ပါတယ်။</p></section>
    <section><h2>၃။ Neural heads နှင့် no-match score</h2>
    <table><tr><th>Head</th><th>Input</th><th>Parameters</th></tr><tr><td>Geometry/context</td><td>Pair15 + query8:IoU၊ relativeposition/size၊ gap၊ uncertainty၊ confidence၊ margins</td><td>1,218</td></tr>
    <tr><td>Visual pair</td><td>အပေါ်ကfeatures + frozen YOLO P3 source/current descriptors64ကို projection16ဖြင့် နှိုင်းခြင်း</td><td>3,282</td></tr></table>
    <div class="eq">candidate score =IoU−0.1+MLP_pair(features)<br>no-match score =MLP_query(context)<br>advantage =candidate score−no-match score−bias<br>Own Hungarian: positive advantageသာ match; zero-cost dummyက unmatchedခွင့်ပေး</div>
    <p>Hidden layersမှာReLU၊ outputမှာLinearသုံးပါတယ်။ Training lossမှာ logsumexp/softmaxပုံစံသုံးပြီး known-positive candidates သို့မဟုတ် verified no-matchကို သင်ပါတယ်။ Sigmoid0.5 gateမဟုတ်သလို rawscoreကို calibrated probabilityလို့ မယူရပါဘူး။</p>
    <p>Pair/no-match outputheadsကို zeroနဲ့ စထားလို့ အစမှာ IoU-extra controlနဲ့ အတိအကျတူပါတယ်။ Detectorconfidence floor0.1နဲ့ recoveryIoU prior0.1က သဘောတရား မတူပါဘူး။ NNမရှိချိန် bias0.1ဆိုရင် effective recoveryIoU floorက0.2ဖြစ်ပါတယ်။</p>
    {example_html}</section>
    <section><h2>၄။ Training၊ validationနှင့် ရွေးချယ်မှု</h2>
    <p>Modelနှစ်မျိုး × seed3ခု=6models trainလုပ်ပါတယ်။ AdamW learningrate0.001၊ weightdecay0.001၊ batch16groups၊ clip5၊ max100epochs/patience12 သုံးပါတယ်။ Positive/no-match training massကို ညီအောင် weightပေးထားပါတယ်။ Validation lossက unweightedဖြစ်ပြီး epoch0 heuristicကိုပါ ချန်ထားပါတယ်။</p>
    {embed(p.OUT / 'learning.png')}
    <p>Checkpointကို validation query lossဖြင့် ရွေးပြီး၊ full validation636framesပေါ်မှာ bias0/0.05/0.1/0.2 နှင့် F1/heuristic controlsကို နှိုင်းပါတယ်။ Selectionက IDF1၊ HOTA၊ fewerIDSW အစဉ်ဖြစ်လို့ IDF1ပိုမြင့်ပေမယ့် FP/IDSWပိုများသည့် policyကို ရွေးနိုင်ပါတယ်။</p>
    <p class="note"><b>Selected pipelines6ခုလုံးက IoU-only bias0.1ကို fallbackရွေးခဲ့ပါတယ်။</b> NNမပါသော အဲဒီresultကို neural improvementလို့ မပြောပါဘူး။ အောက်ပါ NNrawbias0 rowsက ကြိုသတ်မှတ်ထားသော diagnostic branchesဖြစ်ပြီး evaluationကိုကြည့်ပြီး seedအကောင်းဆုံးရွေးထားတာ မဟုတ်ပါဘူး။</p></section>
    <section><h2>၅။ Evaluation625frames ရလဒ်</h2>{table}{embed(p.OUT / 'comparison.png')}
    <p><b>Matched-scope learning signal:</b> Geometry NNrawbias0က fixed IoU-extra bias0ထက် mean IDF1 <b>{float(raw_geo['IDF1_mean']) - fixed['IDF1']:+.3f}</b> points၊ HOTA <b>{float(raw_geo['HOTA_mean']) - fixed['HOTA']:+.3f}</b> points ကောင်းပါတယ်။ Seedသုံးခုလုံးမှာ IDF1တက်ပြီး FP/IDSWလျော့ပါတယ်။</p>
    <p><b>မူလF1နဲ့တော့ trade-off ရှိပါတယ်။</b> GeometryNN rawမှာ IDF1/HOTAက meanပိုမြင့်ပေမယ့် FPmean1,412.7က F1၏595ထက် အများကြီးများပြီး IDSWmean20.33က14ထက်များပါတယ်။ Visual featuresထည့်ခြင်းကလည်း seedအလိုက် မတည်ငြိမ်ပါဘူး။ Best seedတစ်ခုတည်းကို ရွေးပြီး အကောင်းဆုံးmodelလို့ မပြောနိုင်ပါဘူး။</p>
    <p>Same119GT-defined low-visibility episodesတွင် F1 same-ID returns2ခု၊ rawgeometry NNတွင် seedအလိုက်4/3/4ခု ရပါတယ်။ Anchorမတွေ့သည့်episodes109–111ခုရှိလို့ recovery improvementကို ခိုင်မာစွာမပြောနိုင်သေးပါဘူး။</p></section>
    <section><h2>၆။ False-positive recovery ကို တကယ် replayစစ်ခြင်း</h2>
    <p>RawNN6ခုနှင့် IoU-extra၏625framesအားလုံးကို cached actual descriptorsဖြင့် ပြန်runပြီး outputအတိအကျတူကြောင်း စစ်ထားပါတယ်။ GT/evaluatorကို replayပြီးမှ သုံးပါတယ်။</p>
    <p>IoU-extra bias0က extra matches <b>{prior_extra['extra_matches']}</b> ခုလုပ်ပြီး အဲဒီအချိန်outputများတွင် TP<b>{prior_extra['TP']}</b>၊ FP<b>{prior_extra['FP']}</b>၊ ignoreဖြင့်ဖယ်ထားတာ<b>{prior_extra['removed_ignore']}</b> ခုပါ။ Extra FP74ခုထဲက <b>{prior_extra['FP_with_source_unknown']}</b> ခုမှာ source GT ownerမရှင်းပါဘူး။ ဒါတွေက NN trainingမှ ဖယ်ထားခဲ့သည့် contextအမျိုးအစား ဖြစ်ပါတယ်။</p>
    <p>Source unknownဆိုတာ sourceကအတုလို့ မဆိုလိုပါဘူး—localization၊ occlusion၊ ambiguity သို့မဟုတ် ignored objectsကြောင့်လည်း ဖြစ်နိုင်ပါတယ်။ Direct extra-stage FPနဲ့ နောက်framesမှာ trackဆက်နေခြင်းကြောင့် ဖြစ်လာသော overall FPကို ခွဲထားပါတယ်။ Extra-stage countတစ်ခုတည်းနဲ့ overallFPအားလုံးကို မရှင်းနိုင်ပါဘူး။</p></section>
    <section><h2>၇။ ပိုအရေးကြီးသော label/action ပြဿနာ</h2>
    <p class="note"><b>Train positive83groupsထဲက {duplicate['summary']['train']['source_person_already_output']}groupsမှာ sourcepersonကို originalstagesက outputထုတ်ပြီးသားပါ။ Validation positive20ထဲက {duplicate['summary']['validation']['source_person_already_output']}groupsလည်း အဲဒီအခြေအနေ ဖြစ်ပါတယ်။</b></p>
    <p>ဥပမာ လူAကို active trackT5နဲ့ outputထုတ်ပြီးသားရှိတယ်။ Old lost trackT2နဲ့ candidateတစ်ခုလည်း လူAပဲဖြစ်တယ်။ “Same person” labelက မှန်ပါတယ်။ ဒါပေမယ့် current late-only designမှာ T5ကိုမဖယ်ဘဲ T2ကိုပါ recoverလုပ်ရင် လူAတစ်ဦးအတွက် outputsနှစ်ခု ဖြစ်နိုင်ပါတယ်။</p>
    <p><b>Identity label မှန်ခြင်းနဲ့ safe recovery action မှန်ခြင်း မတူပါဘူး။</b> ဒီexperiment၏local pair labelsက same-personကို သင်ပေးပေမယ့် already-covered personအတွက် duplicate recoveryမလုပ်ရဆိုသော global eligibilityကို မထည့်ထားသေးပါဘူး။ ဒါက post-hoc auditမှာတွေ့သည့် limitationဖြစ်ပြီး labelsကို ပြောင်းပြီးထပ်trainပြီးသားလို့ မဆိုပါဘူး။ All149 retained inputgroupsကို cachedrolloutမှ ပြန်တူကြောင်း စစ်ထားပါတယ်။</p></section>
    <section><h2>၈။ တကယ့် qualitative video</h2>
    <p>{case['sequence']}၊ localframe{case['frame']}၊ GT{case['gt_id']}မှာ IoU-only extraက IDSWဖြစ်ပေမယ့် first configured geometryNNseed၏ rawbias0မှာ အဲဒီGT/frameတွင် IDSWမဖြစ်ပါဘူး။ နှစ်ဖက်လုံး currentGTကို matchထားသည့်caseကို ရွေးထားပါတယ်။</p>
    <img src="example.jpg" alt="Raw geometry association versus same-scope IoU control"><video controls preload="metadata" src="IoU_vs_raw_geometry_NN.mp4"></video>
    <p><a href="IoU_vs_raw_geometry_NN.mp4">Videoဖွင့်ရန်</a> · Modelက validation-selectedမဟုတ်သော rawdiagnostic branchပါ။ First configured seedကို သုံးပြီး caseကို evaluationနောက်မှ ရွေးထားပါတယ်။ Mainresultsက all3seedsပါဝင်ပါတယ်။ GTက offline crop/annotationသာဖြစ်ပြီး inference inputမဟုတ်ပါဘူး။ Source30FPS၊ playback10FPS ဖြစ်ပါတယ်။ Rollout comparisonဖြစ်ပြီး singleupdate၏causal proofမဟုတ်ပါဘူး။</p></section>
    <section><h2>၉။ နောက် experimentမှာ ဘာပြင်ရမလဲ?</h2><ol>
    <li><b>Recovery-eligibility labelsကို ပြင်ပါ။</b> Current late-only policyအတွက် already-output personကို secondtrackနဲ့ ထပ်မထုတ်ရန် no-match/blocked actionအဖြစ် သတ်မှတ်ရပါမယ်။ Identity labelsကို မမှားဘူးလို့ယူနိုင်ပေမယ့် action labelsက ထပ်လိုပါတယ်။</li>
    <li><b>GT-free global context ထည့်ပါ။</b> Candidate/source predictionနှင့် originalstages၏ protected outputboxesတို့ overlap၊ recent high-confidence history စသည်တို့ကို modelထဲထည့်နိုင်ပါတယ်။ GT already-covered flagကို onlineinputအဖြစ် မသုံးရပါဘူး။</li>
    <li><b>Unknown source casesကို သီးခြား audit/labelလုပ်ပါ။</b> အကုန် negativeမသတ်မှတ်ပါနဲ့။ အဲဒီdistributionကို မသင်ဘဲ clean sourcesပေါ်က classifierနဲ့ realextraFPအားလုံးကို ထိန်းနိုင်မယ်လို့ မမျှော်လင့်သင့်ပါဘူး။</li>
    <li><b>ရွေးချယ်မှုပိုမိုခိုင်မာစေပါ။</b> Realqueries116/33သာရှိခြင်း၊ repeatedly examinedscenes၊ seedvarianceကြီးခြင်းကြောင့် scene-wisevalidationနှင့် reserveddataလိုပါတယ်။ ယခုevaluationကိုကြည့်ပြီး bias/seedကို ပြန်မရွေးထားပါဘူး။</li></ol>
    <p>ယခုအဆင့်မှာ epochsထပ်တိုးခြင်း သို့မဟုတ် YOLO Neckကိုချက်ချင်းunfreezeလုပ်ခြင်းထက် <b>label/action eligibilityနှင့် missing global context</b> ကို အရင်ပြင်သင့်ပါတယ်။</p></section>
    <section><h2>ဆရာကို ပြောရန် Korean script</h2>
    <p lang="ko">이번에는 위치 보정 대신, 실제 lost-track 후보가 같은 사람인지와 연결하지 않을지를 학습했습니다. 학습용 query는116개였고, 그중83개는 같은 사람 후보가 있었고33개는 no-match였습니다. 같은 후보 범위의 IoU-only recovery와 비교하면 기하정보 MLP의 raw 결과는 세 seed 모두 IDF1이 높고 FP와 ID switch가 적었습니다. 하지만 원래 F1보다 FP가 여전히 많았고, 검증에서는 신경망 대신 IoU 설정이 선택됐습니다. 추가로 중요한 문제를 찾았습니다. Positive query83개 중45개는 원래 단계에서 이미 그 사람을 출력하고 있었습니다. 같은 사람이라는 label은 맞아도, 추가 recovery를 하면 중복 출력이 생길 수 있습니다. 따라서 다음에는 단순히 더 학습하기보다 recovery 가능 여부의 label과 이미 연결된 track 정보를 먼저 보완하겠습니다.</p>
    <p>“တကယ့် lost-track casesပေါ်မှာ matching/no-matchကို trainထားပါတယ်။ Scopeတူသော IoU-controlထက် NNမှာ learning signalရှိပေမယ့် မူလbaselineထက် FPများနေသေးပါတယ်။ Same-person positiveဖြစ်ရုံနဲ့ safe recoveryမဟုတ်ကြောင်း၊ already-output personကို ထပ်recoverမလုပ်ရန် labelနှင့်globalcontextလိုကြောင်း တွေ့ရပါတယ်။”</p></section>
    <small>Development experiment only: scenes previously examined,3seeds, no significance/independent-generalization claim. Same625frames/320resolution; do not compare absolute scores to old640-resolution studies. Frozen Ultralytics YOLO features, no OSNet; own KF/Hungarian and custom neural association. Full sequence metrics, no frame-chunk IDF1/HOTA averaging.</small></main></html>'''
    (p.OUT / 'report_my.html').write_text(doc)
    p.save(p.OUT / 'delivery_checks.json', dict(checks=checks,
           replay=json.loads((p.OUT / 'replay_checks.json').read_text()), claimed_person=duplicate,
           code_sha256={f.name: p.digest(f) for f in p.HERE.glob('*.py')},
           artifact_sha256={f.name: p.digest(f) for f in p.OUT.iterdir() if f.is_file() and f.name != 'delivery_checks.json'}))
    print(p.OUT / 'report_my.html', flush=True)


if __name__ == '__main__':
    main()
