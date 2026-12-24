"""Burmese account of the implemented shared model, including null results."""
import setup as s
import json,csv,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/joint_v7_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def read(path):return list(csv.DictReader(path.open()))
def main():
    summaries=[json.loads((s.OUT/'models'/f'joint_s{seed}'/'summary.json').read_text()) for seed in s.SEEDS]
    selections=[json.loads((s.OUT/'selection'/f'{seed}.json').read_text()) for seed in s.SEEDS]
    from eval_utils import typed
    metrics=[typed(r) for r in read(s.OUT/'tracking/evaluation/combined_metrics.csv')]
    warm=next(r for r in metrics if r['variant']=='warm_a000')
    groups={'v7_no_motion':[],'v7_raw_motion':[],'v7_validation_selected':[]}
    for seed,choice in zip(s.SEEDS,selections):
        for group,name in [('v7_no_motion',f'joint_s{seed}_a000'),('v7_raw_motion',f'joint_s{seed}_a100'),('v7_validation_selected',choice['variant'])]:
            groups[group].append(next(r for r in metrics if r['variant']==name))
    means=[]
    for group,records in groups.items():
        row=dict(method=group)
        for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']:
            row[k]=float(np.mean([r[k] for r in records]));row[k+'_SD']=float(np.std([r[k] for r in records],ddof=1))
        means.append(row)
    s.write(s.OUT/'mean_metrics.csv',means)
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for ax,key in zip(axes,['IDF1','HOTA','IDSW']):
        vals=[r[key] for r in means];sd=[r[key+'_SD'] for r in means]
        ax.bar(['V7 detector\nMotion off','V7 detector\nMotion on','V7 selected\nvalidation alpha'],vals,yerr=sd,capsize=5,color=['#8592a0','#7662bd','#129a8c'])
        ax.set_title(key+(' (lower better)' if key=='IDSW' else ' (higher better)'))
        ax.axhline(warm[key],color='#ba5872',ls='--',label='Previous warm reference');ax.legend(fontsize=8)
        for i,v in enumerate(vals):ax.text(i,v+max(max(vals)*.025,.1),f'{v:.3f}',ha='center')
    count_epoch0=sum(a['best_epoch']==0 for a in summaries)
    fig.suptitle(f'Own shared detection-motion model | 625-frame development evaluation\n3-seed selected checkpoints ({count_epoch0} epoch0); mean ± SD; alpha0 = motion off')
    fig.savefig(s.OUT/'tracking_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for seed in s.SEEDS:
        h=read(s.OUT/'models'/f'joint_s{seed}'/'epochs.csv')
        for ax,key in zip(axes,['validation_joint','validation_motion','endpoint_RMSE']):
            ax.plot([int(r['epoch']) for r in h],[float(r[key]) for r in h],marker='o',label=str(seed));ax.set_title(key);ax.set_xlabel('epoch');ax.legend(fontsize=8)
    fig.savefig(s.OUT/'training.png',dpi=160);plt.close(fig)
    gradients=json.loads((s.OUT/'gradient_checks.json').read_text())
    arrows='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 560" role="img" aria-label="Shared YOLO detection and motion model"><defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8" fill="#5b507b"/></marker></defs><style>text{font-family:Arial;fill:#29243e;font-size:19px}.box{fill:#eeebfa;stroke:#7762ad;stroke-width:2}.a{stroke:#5b507b;stroke-width:3;marker-end:url(#arrow);fill:none}</style><rect width="1000" height="560" fill="#fff"/><rect x="250" y="10" width="500" height="55" rx="12" class="box"/><text x="500" y="45" text-anchor="middle">Previous + Current images (320 × 320)</text><path d="M500,65 V95" class="a"/><rect x="170" y="100" width="660" height="65" rx="12" class="box"/><text x="500" y="140" text-anchor="middle">Shared YOLOv8n Backbone + Neck — TRAINABLE</text><path d="M350,165 V215" class="a"/><path d="M650,165 V215" class="a"/><rect x="35" y="220" width="420" height="105" rx="12" class="box"/><text x="245" y="252" text-anchor="middle">Detection Head</text><text x="245" y="282" text-anchor="middle">Boxes + scores | Ldet</text><rect x="505" y="220" width="460" height="105" rx="12" class="box"/><text x="735" y="250" text-anchor="middle">Own Compact Temporal Motion Head</text><text x="735" y="282" text-anchor="middle">P3 regions + past KF context | Lmotion</text><text x="500" y="365" text-anchor="middle">Ltotal = Ldet + 10 × Lmotion → BACKPROPAGATION</text><path d="M245,325 V410 H500" class="a"/><path d="M735,325 V410 H500" class="a"/><rect x="170" y="425" width="660" height="65" rx="12" class="box"/><text x="500" y="465" text-anchor="middle">Own Kalman + Hungarian + lifecycle → tracked IDs</text><text x="500" y="535" text-anchor="middle">NMS / Hungarian / lifecycle remain outside the training graph</text></svg>'''
    (s.OUT/'architecture.svg').write_text(arrows)
    rawtable='<table><tr><th>Model / α</th><th>IDF1 ↑</th><th>HOTA ↑</th><th>IDSW ↓</th><th>FP ↓</th><th>FN ↓</th><th>Frag ↓</th></tr>'
    for row in metrics:
        if row['variant']=='warm_a100':continue
        rawtable+='<tr><td>'+row['variant']+'</td>'+''.join(f'<td>{row[k]:.3f}</td>' if k in ['IDF1','HOTA'] else f'<td>{row[k]}</td>' for k in ['IDF1','HOTA','IDSW','FP','FN','Frag'])+'</tr>'
    rawtable+='</table>'
    train_table='<table><tr><th>Seed</th><th>Epochs run</th><th>Selected epoch</th><th>Validation motion RMSE</th><th>Tracking α</th></tr>'
    for a,c in zip(summaries,selections):train_table+=f"<tr><td>{a['seed']}</td><td>{a['epochs']}</td><td>{a['best_epoch']}</td><td>{a['selected_validation']['endpoint_RMSE']:.5f}</td><td>{c['alpha']}</td></tr>"
    train_table+='</table>'
    gradient_table='<table><tr><th>Loss</th><th>Backbone</th><th>Neck</th><th>Detect head</th><th>Motion head</th></tr>'
    for loss,gs in gradients['loss_specific_gradient_norms'].items():gradient_table+='<tr><td>'+loss+'</td>'+''.join(f'<td>{gs[k]:.6g}</td>' for k in ['backbone','neck','detection_head','motion_head'])+'</tr>'
    gradient_table+='</table>'
    active=sum(a['best_epoch']>0 for a in summaries);alpha_active=sum(c['alpha']>0 and a['best_epoch']>0 for a,c in zip(summaries,selections))
    paired=[];interpretation=''
    for a in summaries:
        off=next(r for r in metrics if r['variant']==f"joint_s{a['seed']}_a000")
        on=next(r for r in metrics if r['variant']==f"joint_s{a['seed']}_a100")
        row=dict(seed=a['seed'],selected_epoch=a['best_epoch'],**{k+'_delta':on[k]-off[k] for k in ['IDF1','HOTA','IDSW','FP','FN','Frag']})
        paired.append(row)
        if a['best_epoch']>0:
            interpretation+=f"<p><b>တကယ် trained checkpoint ရွေးထားသော seed {a['seed']}</b>: တူညီတဲ့ V7 detector နဲ့ motion off → on မှာ IDF1 <b>{off['IDF1']:.3f} → {on['IDF1']:.3f}</b>၊ HOTA {off['HOTA']:.3f} → {on['HOTA']:.3f}၊ IDSW {off['IDSW']} → {on['IDSW']}၊ FP {off['FP']} → {on['FP']}၊ FN {off['FN']} → {on['FN']}၊ Frag {off['Frag']} → {on['Frag']} ဖြစ်ပါတယ်။</p>"
    s.write(s.OUT/'paired_motion_deltas.csv',paired)
    interpretation+=f"<p>Motion module က အဲဒီ model အတွင်း အနည်းငယ်ကူညီပေမယ့် old warm reference IDF1 {warm['IDF1']:.3f} / HOTA {warm['HOTA']:.3f} ကို မကျော်ပါ။ Motion-off မှာကတည်းက reference ထက် tracking ကျနေခြင်းကြောင့် shared fine-tuning က detector outputs ကို ပြောင်းလဲထားတဲ့ အကျိုးကိုပါ သတိထားရပါမယ်။ ဒါကို detector AP ကျတယ်လို့ မဆိုလိုပါ—AP မတိုင်းထားပါ။</p><div class='callout'><b>Model တည်ဆောက်ခြင်းနဲ့ joint backpropagation ကို အတည်ပြုပြီးပါပြီ။ Overall tracking ပိုကောင်းတဲ့ model ဖြစ်ပြီလို့တော့ မဆိုနိုင်သေးပါ။</b> နောက်ဆက်စမ်းသပ်မှုမှာ epochs တိုးရုံထက် train-only loss/gradient balance၊ shared-layer update အတိုင်းအတာနဲ့ simulated-gap data ရဲ့ ကန့်သတ်ချက်ကို ခွဲစစ်ဖို့ လိုပါတယ်။ ဒီပြင်ဆင်ချက်များကို ယခု run မှာ မစမ်းရသေးပါ။</div>"
    text=f'''<!doctype html><html lang="my"><meta charset="utf-8"><title>V7 — Own shared detection-motion model</title><style>body{{font-family:Arial,"Myanmar Sangam MN",sans-serif;color:#29243e;background:#f4f2f8;max-width:1120px;margin:auto;padding:30px;line-height:1.95}}section{{background:white;padding:25px;border-radius:16px;margin:20px 0}}h1,h2{{color:#5a438f}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #ddd}}.callout{{background:#eeebfa;padding:18px;border-radius:12px}}code{{background:#eee;padding:3px}}</style>
<h1>ကိုယ်ပိုင် Shared YOLOv8 + Motion Model — V7</h1><p>2026-12-01 • Detection / motion ပူးတွဲသင်ယူခြင်း • ရလဒ်ကောင်းရမယ်လို့ ကြိုမယူဆထားသော development experiment</p>
<section><h2>၁။ ဆရာ့ flow ကို ဘယ်လို အကောင်အထည်ဖော်ထားသလဲ?</h2><img src="architecture.svg"><p>ယခင် frozen-feature experiment တွေနဲ့ မတူဘဲ ဒီ model မှာ <b>YOLO Backbone၊ Neck၊ Detection Head နဲ့ ကိုယ်ပိုင် Motion Head ကို update လုပ်ပါတယ်။</b> Pretrained YOLO ကို သုံးထားတဲ့အတွက် detector အစအဆုံး ကိုယ်တိုင်ရေးထားတာလို့ မပြောပါဘူး။ ကိုယ်တိုင်တည်ဆောက်ထားတာက temporal feature pooling၊ compact motion network၊ joint-loss wiring၊ training/validation နဲ့ own tracker integration တို့ဖြစ်ပါတယ်။</p><p>Architecture အသစ်ဆိုတာ ဒီ project ရဲ့ ကိုယ်ပိုင် integration/head ဖြစ်ပြီး literature မှာ မရှိဖူးတဲ့ research novelty ဖြစ်ပြီလို့ မဆိုပါ။ အရင် v2 warm detector epoch6 ကနေ ဆက် fine-tune လုပ်တာဖြစ်ပြီး from scratch မဟုတ်ပါ။</p></section>
<section><h2>၂။ Motion Head ထဲ ဘာဝင်သလဲ?</h2><p>Previous P3 region feature ကို 64 values၊ current P3 region ကို 64 values၊ နှစ်ခုရဲ့ difference ကို 64 values အဖြစ် average pooling လုပ်ပါတယ်။ Previous region ကို past box ပတ်ဝန်းကျင်ကယူပြီး current region ကို <b>Kalman ခန့်မှန်းရာပတ်ဝန်းကျင်</b> ကယူပါတယ်။ Current GT box နေရာကို ROI အဖြစ် မပေးပါဘူး။</p><p>Visual192 + causal KF context18 = <b>210 inputs → Linear64 → ReLU → Linear32 → ReLU → Linear2</b>။ Visual LayerNorm ပါဝင်ပြီး head trainable parameters <b>{summaries[0]['head_parameters']:,}</b> ရှိပါတယ်။ Context ထဲမှာ past box position/size၊ KF ရွေ့လျားမှု/velocity၊ uncertainty၊ gap၊ last confidence၊ observation history တို့ပါပါတယ်။</p><p><b>δ = 0.25 × tanh(MLP output)</b><br><b>c_corrected = c_KF + α × δ ⊙ (past box width, height)</b></p><p>ဥပမာ past width=40pixels၊ δx=0.1၊ α=1 ဆိုရင် KF ခန့်မှန်း centre ကို x ဘက် 4pixels ပြင်ပေးပါတယ်။ ဒါက same-person probability မဟုတ်ပါ။ Head output က x/y location correction ဖြစ်ပါတယ်။ Output bound ကြောင့် axis တစ်ခုစီမှာ past box size ရဲ့ 25% အတွင်းသာ ပြင်နိုင်ပါတယ်။ Training targets 2,455 ခုထဲက 238 ခုနဲ့ validation 206 ခုထဲက 23 ခုဟာ ဒီ bound ကို အနည်းဆုံး axis တစ်ခုမှာ ကျော်နေပါတယ်။ အဲဒီ cases တွေကို အပြည့်ပြင်ပေးနိုင်မယ့် capacity မရှိပါ။ Targets ကိုတော့ clip မလုပ်ထားပါ။</p></section>
<section><h2>၃။ Loss နဲ့ backpropagation</h2><p><b>Ltotal = Ldet + 10 × [SmoothL1(δ, target) + 0.01 mean(δ²)]</b><br>target = (GT current centre − KF predicted centre) / past box size</p><p>Ldet က boxes/classes မှန်အောင်သင်ပြီး Lmotion က KF centre ကို ဘယ်လောက်ပြင်ရမလဲ သင်ပါတယ်။ <code>loss.backward()</code> နဲ့ gradients တွက်ပြီး <code>optimizer.step()</code> နဲ့ shared weights နဲ့ heads တွေ ပြင်ပါတယ်။ <b>YOLO frozen မဟုတ်ပါ။</b> Fixed DFL integral weights နဲ့ BatchNorm running statistics ကိုသာ ထိန်းထားပါတယ်။ BN affine weights တွေ trainable ဖြစ်ပါတယ်။</p><p>Head ကို zero output နဲ့ initialize လုပ်ထားလို့ first step မတိုင်ခင် motion-loss gradient က shared layers ကို မရောက်သေးပါ။ တကယ် training step တစ်ခုလုပ်ပြီး output weights nonzero ဖြစ်သွားမှ motion-only backward ကို ခွဲစစ်ထားပါတယ်။</p>{gradient_table}<p>Gradient values တွေက train batch တစ်ခုမှာ စစ်ထားတာပါ။ Motion gradient shared layers အထိ ရောက်တာ အတည်ပြုနိုင်ပေမယ့် detection gradient ထက် အားနည်းနေပါတယ်။ Gradient ရောက်တာတစ်ခုတည်းနဲ့ tracking တိုးတက်ပြီလို့ မဆိုနိုင်ပါ။ NMS/Hungarian/Kalman lifecycle အဆင့်များကို loss ထဲကနေ end-to-end train မလုပ်ထားပါ။</p></section>
<section><h2>၄။ Data / training</h2><p>Train MOT17-04/05/11 မှ <b>240 image pairs၊ 2,455 transitions</b>။ Validation MOT17-09/13 မှ <b>56 pairs၊ 206 transitions</b>။ ကိုယ်ပိုင် tracker ရဲ့ past KF snapshots ကိုယူပြီး gap1/2/4/8 frames အတွက် observations မဝင်ဘူးလို့ simulate လုပ်ထားတဲ့ အဟောင်း v3 data ကို reuse လုပ်ပါတယ်။ <b>Natural occlusion cases အစစ်အရေအတွက် မဟုတ်ပါ။</b></p><p>AdamW: detector lr1e−5၊ motion head lr1e−4၊ max20epochs၊ validation joint loss မတိုးတာ4epochs ဆက်ဖြစ်ရင်ရပ်ပါတယ်။ Best checkpoint ကို validation joint objective နဲ့ ရွေးပြီး epoch0 ကိုလည်း လက်ခံပါတယ်။ All scenes တွေကို ယခင် research မှာ စစ်ထားပြီးသားဖြစ်လို့ pristine held-out claim မလုပ်ပါ။</p>{train_table}<p>Selected checkpoint တွေထဲမှာ တကယ် train ပြီးသား epoch ကိုရွေးတာ <b>{active}/3</b> ရှိပါတယ်။ Epoch0 ရွေးရင် untrained motion head ဖြစ်ပြီး neural learning benefit လို့ မတွက်ပါ။</p><img src="training.png"></section>
<section><h2>၅။ ကိုယ်ပိုင် model ကို tracking မှာ စမ်းခြင်း</h2><p>V7 detector တစ်ခုချင်းအတွက် motion off (α=0) နဲ့ motion on (α=1) ကို <b>တူညီတဲ့ detections</b> ပေါ်မှာ run ပါတယ်။ ဒါမှ motion contribution ကို ခွဲနိုင်ပါတယ်။ α=0 က မူလအဟောင်း baseline ပြန်သုံးတာမဟုတ်ဘဲ <b>V7 detector ရဲ့ motion-off ablation</b> ဖြစ်ပါတယ်။</p><p>Validation636frames ပေါ်မှာ α=0/.25/.5/1 ထဲက IDF1 → HOTA → fewerIDSW အစဉ်နဲ့ရွေးပြီး evaluation625frames (02/10) မစခင် choices ကို hash နဲ့ထိန်းထားပါတယ်။ ဒီ experiment ရဲ့ selected row မှာ old warm system fallback မပါပါ။ Trained motion ကို တကယ်အသုံးပြုထားသော selections က <b>{alpha_active}/3</b> ဖြစ်ပါတယ်။</p><img src="tracking_comparison.png">{rawtable}<p>Seed တစ်ခုချင်းအကြား detector weights မတူလို့ detections မတူနိုင်ပါ။ Motion on/off ကို seed တစ်ခုအတွင်းသာ တူညီသော detections နဲ့ နှိုင်းပါတယ်။ Mean±SD က significance test/CI မဟုတ်ပါ။ IDF1/HOTA ကို complete sequence နဲ့တွက်ပြီး frame chunks ပျမ်းမျှ မယူပါ။</p></section>
<section><h2>၆။ ရလဒ်ကို ဘယ်လို နားလည်ရမလဲ?</h2>{interpretation}</section>
<section><h2>၇။ ဆရာကို ရှင်းပြနိုင်တဲ့ စာသား</h2><p>교수님께서 보여 주신 흐름에 맞춰, YOLOv8의 특징을 검출과 움직임 보정에 함께 사용하는 모델을 구현했습니다. 이전 실험과 달리 이번에는 YOLO의 backbone과 neck도 고정하지 않고, 검출 손실과 움직임 손실을 함께 역전파했습니다. 제가 만든 작은 motion head는 이전과 현재의 영역 특징, 그리고 과거 정보로 계산한 Kalman 상태를 받아 위치 보정값을 출력합니다. 움직임 손실의 gradient가 공유 계층까지 도달하는 것도 확인했습니다. 같은 detection에서 motion을 켜면 작은 개선은 있었지만, 전체 시스템은 이전 reference보다 좋지 않았습니다. 세 seed 중 두 개는 검증에서 epoch0가 선택되었기 때문에 학습 효과로 해석하지 않았습니다. 다음에는 학습 횟수만 늘리기보다 손실의 균형과 공유 계층 업데이트의 영향을 먼저 확인하겠습니다.</p></section>
<section><h2>၈။ ဖိုင်များ</h2><p><a href="plan.json">Protocol</a> · <a href="gradient_checks.json">Gradient audit</a> · <a href="mean_metrics.csv">3-seed means</a> · <a href="paired_motion_deltas.csv">Paired motion contribution</a> · <a href="tracking/evaluation/combined_metrics.csv">Full tracking metrics</a> · <a href="tracking_checks.json">Runtime checks</a></p></section></html>'''
    (s.OUT/'report_my.html').write_text(text)
    s.save(s.OUT/'checks.json',dict(complete=True,shared_layers_trainable=True,motion_gradient_reaches_backbone_neck=True,
        heads_parameters=summaries[0]['head_parameters'],seed_count=3,selected_trained_epochs=active,selected_trained_motion=alpha_active,
        old_baseline_not_deployment_fallback=True,no_end_to_end_gradient_through_Hungarian=True,development_only=True))
    files=list(s.HERE.glob('*.py'))+list(s.OUT.glob('*.json'))+list(s.OUT.glob('*.csv'))+list(s.OUT.glob('*.png'))+list(s.OUT.glob('*.svg'))+list(s.OUT.glob('*.html'))
    if (s.HERE/'README.md').exists():files.append(s.HERE/'README.md')
    s.save(s.OUT/'delivery_checks.json',dict(hashes={str(f.relative_to(s.HERE)):s.digest(f) for f in files if f.name!='delivery_checks.json'}))
    print(s.OUT/'report_my.html')
if __name__=='__main__':main()
