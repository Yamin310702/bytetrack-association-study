"""Verify preserved baseline and create a compact research report from measured CSVs."""
from pathlib import Path
import os,csv,json,hashlib,statistics as st,html
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_v12_matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'identity_early_v11';SEEDS=[20261201,20261202,20261203]
def read(p):return list(csv.DictReader(p.open()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False))
def write(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tr(phase):return read(OUT/'tracking'/phase/'combined_metrics.csv')
def det(phase):return read(OUT/'tracking'/phase/'detector_metrics.csv')
def find(rows,tag):return next(r for r in rows if r['variant']==tag)
def tag(seed,size,g):return f's{seed}_r{size}_g{round(g*100):03d}'
def mean(rows,key):return st.mean(float(r[key]) for r in rows)
def table(rows,fields,labels=None):
    def fmt(v):
        try:
            x=float(v);return f'{x:,.0f}' if x.is_integer() else f'{x:,.3f}'
        except (ValueError,TypeError):return html.escape(str(v))
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in (labels or fields))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k in fields)+'</tr>' for r in rows)+'</tbody></table></div>'

def main():
    plan=json.loads((OUT/'plan.json').read_text());checks={};baseline_cases=0
    for p,v in plan['inference_source_sha256'].items():assert sha(HERE.parent/p)==v
    for seed in SEEDS:assert sha(Path(plan['checkpoints'][str(seed)]['path']))==plan['checkpoints'][str(seed)]['sha256']
    checks['prior_inference_sources_and_checkpoints_unchanged']=True
    frozen=json.loads((OUT/'selection_frozen.json').read_text());choices={s:json.loads((OUT/'selection'/f'{s}.json').read_text()) for s in SEEDS}
    for s in SEEDS:assert sha(OUT/'selection'/f'{s}.json')==frozen[str(s)]['selection_sha256']
    checks['selection_hashes_preserved_after_evaluation']=True
    for phase in ['validation','evaluation']:
        now=tr(phase);old=read(OLD/'results/tracking'/phase/'combined_metrics.csv')
        for seed in SEEDS:
            for g in [0,{20261201:.2,20261202:.2,20261203:.05}[seed]]:
                r=find(now,tag(seed,320,g));q=find(old,f'expanded_ES_s{seed}_g{round(g*100):03d}')
                for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert int(r[k])==int(q[k]),(phase,seed,k)
                for k in ['HOTA','IDF1']:assert abs(float(r[k])-float(q[k]))<1e-9
                baseline_cases+=1
            marker=json.loads((OUT/'tracking'/phase/'inference'/f's{seed}_r320.json').read_text())
            assert len(marker['reference320_checks'])==4 and all(x['exports_exact_V11'] for x in marker['reference320_checks'])
        m=json.loads((OUT/'tracking'/phase/'metric_checks.json').read_text())
        assert all(m[k] for k in ['all_identity_counts_independent_oracle_verified','all_FN_partitions_match_native','detection_IoU_independently_verified','numpy_input_mutation_test_passed'])
    checks.update(baseline_metric_rows_reproduced=baseline_cases,baseline_full_arrays_and_detections_exact=True,independent_identity_and_IoU_and_FN_partitions=True)
    tests=json.loads((OUT/'AP_geometry_tests.json').read_text());assert all(tests.values());checks['AP_geometry_tests']=tests
    evals=tr('evaluation');dets=det('evaluation');val=tr('validation');vd=det('validation')
    selected=[];base=[];selected_d=[];base_d=[];per=[]
    gammas={20261201:.2,20261202:.2,20261203:.05}
    for seed in SEEDS:
        q=choices[seed]['joint'];b=find(evals,tag(seed,320,gammas[seed]));r=find(evals,tag(seed,q['size'],q['gamma']));base.append(b);selected.append(r)
        db=next(x for x in dets if int(x['seed'])==seed and int(x['size'])==320);dr=next(x for x in dets if int(x['seed'])==seed and int(x['size'])==q['size']);base_d.append(db);selected_d.append(dr)
        for name,row in [('320 reference',b),('Validation-selected',r)]:per.append(dict(seed=seed,setting=name,**{k:row[k] for k in ['variant','IDF1','HOTA','FP','FN','IDSW','Frag','TP']}))
    write(OUT/'evaluation_comparison.csv',per)
    fields=['IDF1','HOTA','FP','FN','IDSW','Frag','TP'];summaries=[]
    for name,rows in [('320 reference',base),('Validation-selected',selected)]:
        r=dict(setting=name)
        for k in fields:r[k]=mean(rows,k);r[k+'_SD']=st.stdev(float(x[k]) for x in rows)
        summaries.append(r)
    write(OUT/'evaluation_means.csv',summaries)
    recommend=json.loads((OUT/'recommended_tracking.json').read_text());seed=recommend['seed'];r=find(evals,tag(seed,recommend['size'],recommend['gamma']));b=find(evals,tag(seed,320,gammas[seed]))
    rd=next(x for x in dets if int(x['seed'])==seed and int(x['size'])==640);bd=next(x for x in dets if int(x['seed'])==seed and int(x['size'])==320)
    summary=dict(exploratory_development_results=True,no_new_training=True,recommended_validation_selected=recommend,
        recommended_evaluation=r,recommended_320_reference=b,recommended_detection_evaluation=rd,recommended_detection_320=bd,
        three_seed_means=summaries,detection_mean_320={k:mean(base_d,k) for k in ['custom_AP50','custom_AP50_95','one_to_one_recall','one_to_one_precision']},
        detection_mean_selected={k:mean(selected_d,k) for k in ['custom_AP50','custom_AP50_95','one_to_one_recall','one_to_one_precision']})
    save(OUT/'summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'#f4f7fb','axes.facecolor':'#f4f7fb'})
    colors=['#8696b0','#127f86'];fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    for ax,k,title in zip(axes,['custom_AP50_95','one_to_one_recall','HOTA'],['Person detection AP50:95*','Detection recall @ score 0.1','Tracking HOTA']):
        means=[];sd=[]
        for size in [320,480,640]:
            if k=='HOTA':rr=[max([x for x in val if x['variant'].startswith(f's{s}_r{size}_')],key=lambda x:float(x['HOTA'])) for s in SEEDS]
            else:rr=[x for x in vd if int(x['size'])==size]
            means.append(mean(rr,k));sd.append(st.stdev(float(x[k]) for x in rr))
        ax.errorbar([320,480,640],means,yerr=sd,fmt='o-',color='#127f86',capsize=5,lw=2);ax.set_xticks([320,480,640]);ax.set_xlabel('Input size');ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Validation: resolution sweep | 3 seed mean +/- SD',fontsize=15);fig.text(.03,.01,'* Custom MOT-preprocessed person AP; not official COCO AP. HOTA: better scoring mode within each validation size.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(OUT/'validation_resolution.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(14,4.6))
    for ax,k in zip(axes,['IDF1','HOTA','FN','IDSW']):
        vv=[mean(base,k),mean(selected,k)];ss=[st.stdev(float(x[k]) for x in rows) for rows in [base,selected]]
        bars=ax.bar(['320','Selected 640'],vv,color=colors,yerr=ss,capsize=4)
        for bar,v in zip(bars,vv):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{v:,.2f}',ha='center',va='bottom',fontsize=10)
        ax.set_title(k+(' (lower better)' if k in ['FN','IDSW'] else ' (higher better)'),fontsize=11);ax.set_ylim(0,max(vv)*1.35+max(ss));ax.grid(axis='y',alpha=.2)
    fig.suptitle('Evaluation: validation-selected policy | 3 seed mean +/- SD',fontsize=15);fig.text(.03,.01,'625 frames, 2 previously examined MOT17 scene windows. Error bars describe seed variation, not confidence intervals.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(OUT/'evaluation_comparison.png',dpi=180);plt.close(fig)
    # Technical video: predetermined first 90 frames, same validation-selected seed.
    import cv2,numpy as np
    scene='MOT17-02-FRCNN';root=OUT/'tracking/evaluation/MOT17/trackers';two=[tag(seed,320,gammas[seed]),tag(seed,640,recommend['gamma'])]
    exports=[np.loadtxt(root/t/'data'/f'{scene}.txt',delimiter=',').reshape(-1,10) for t in two]
    video=OUT/'before_after_90frames.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),30,(1920,580));assert writer.isOpened()
    data=Path('/Users/yaminmyataung/Downloads/MOT17/train')
    for frame in range(1,91):
        raw=cv2.imread(str(data/scene/'img1'/f'{301+frame:06d}.jpg'));assert raw is not None;panels=[]
        for idx,rows in enumerate(exports):
            image=cv2.resize(raw,(960,540));p=np.full((580,960,3),(36,28,23),np.uint8);p[40:]=image
            for row in rows[rows[:,0]==frame]:
                _,tid,x,y,w,h,*_=row;color=(int(tid)*67%180+65,int(tid)*97%180+65,int(tid)*31%180+65)
                x,y,w,h=[round(v*.5) for v in [x,y,w,h]];cv2.rectangle(p,(x,y+40),(x+w,y+h+40),color,2);cv2.putText(p,f'ID{int(tid)}',(x,max(55,y+36)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
            title=('BEFORE: input 320' if idx==0 else 'AFTER: input 640')+f' | frame {frame} | same checkpoint'
            cv2.putText(p,title,(14,26),cv2.FONT_HERSHEY_SIMPLEX,.63,(240,245,250),1);panels.append(p)
        combined=np.concatenate(panels,axis=1);writer.write(combined)
        if frame==45:cv2.imwrite(str(OUT/'before_after_preview.jpg'),combined)
    writer.release();cap=cv2.VideoCapture(str(video));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==90;ok,_=cap.read();assert ok;cap.release();checks['cached_output_video_90_frames_decodable']=True
    demo=OUT/'selected_tracking_90frames.txt'
    if demo.exists():
        actual=np.loadtxt(demo,delimiter=',').reshape(-1,10);expected=exports[1][exports[1][:,0]<=90];np.testing.assert_array_equal(actual,expected);checks['standalone_video_runner_exact_90_frame_outputs']=True
    save(OUT/'verification.json',checks)
    dec=read(OUT/'tracking/evaluation/FN_decomposition.csv');decr=[]
    for name,t in [('320 reference',two[0]),('Selected 640',two[1])]:
        rr=[x for x in dec if x['variant']==t];decr.append(dict(setting=name,**{k:sum(int(x[k]) for x in rr) for k in ['FN','no_raw_box','raw_box_present']}))
    tim=[]
    for size in [320,640]:
        rr=read(OUT/'tracking/evaluation/timing'/f's{seed}_r{size}.csv');frames=sum(int(x['frames']) for x in rr);sec=sum(float(x['seconds']) for x in rr);forward=sum(float(x['detector_forward_seconds']) for x in rr)
        tim.append(dict(input=size,experimental_FPS=frames/sec,detector_forward_ms=1000*forward/frames))
    h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Detection + Tracking • Resolution V12</title><style>
    body{margin:0;background:#eef3f7;color:#20354b;font:16px/1.85 'Myanmar MN','Noto Sans Myanmar',Arial,sans-serif}main{max-width:1080px;margin:auto;padding:40px 24px}h1{font-size:30px;line-height:1.5}h2{font-size:22px;color:#096d73}section{background:white;border-radius:18px;padding:26px;margin:22px 0;box-shadow:0 5px 22px #21334709}img,video{width:100%;border-radius:12px}table{border-collapse:collapse;width:100%;font:14px/1.6 Arial,sans-serif}th,td{padding:10px;border-bottom:1px solid #dfe7ee;text-align:left}th{color:#076e75;background:#eef8f6}.scroll{overflow-x:auto}.lead{font-size:20px}.note{background:#fff4dc;padding:16px;border-radius:12px}code{font-family:monospace;word-break:break-all}a{color:#087b83}.pill{color:#087b83;font-weight:bold}small{color:#546a80}</style><main>
    <div class="pill">OWN SHARED MODEL • EXPERIMENT V12 • 2026-12-01</div><h1>Detection နဲ့ Tracking နှစ်ခုလုံး<br>ပိုကောင်းအောင် စမ်းသပ်ခြင်း</h1>'''
    h+=f'''<section><h2>၁။ အဓိက အဖြေ</h2><p class="lead">လက်ရှိ စမ်းထားတဲ့ setting တွေအတွင်း၊ <b>input 640</b> က detector နဲ့ tracker နှစ်ခုလုံးကို သိသိသာသာ ကောင်းလာစေပါတယ်။</p><p>ဒီတစ်ကြိမ် model အသစ် မလေ့ကျင့်ပါ။ အရင် backpropagation နဲ့ လေ့ကျင့်ထားတဲ့ ကိုယ်ပိုင် shared YOLOv8n + Motion MLP + Identity MLP ကိုပဲ သုံးပြီး input 320 / 480 / 640 နဲ့ identity score ဖွင့်/ပိတ်ကို နှိုင်းယှဉ်ပါတယ်။ Weight တွေ မပြောင်းပါ။</p><p class="note">“ကမ္ဘာ့အကောင်းဆုံး model” ရပြီလို့ မဆိုနိုင်ပါ။ စမ်းသပ်ထားတဲ့ development settings ထဲက ပိုကောင်းတဲ့ candidate ရရှိတာပါ။ Scene တွေကို အရင်က ကြည့်ခဲ့ပြီးဖြစ်လို့ မမြင်ဖူးတဲ့ final test သက်သေ မဟုတ်သေးပါ။</p></section>'''
    h+='''<section><h2>၂။ ဘာကြောင့် input size ကို စမ်းသလဲ?</h2><p>320 validation မှာ tracker က လွတ်သွားတဲ့ FN 11,849 ခုကို seed သုံးခု ပေါင်းစစ်ခဲ့ပါတယ်။ အဲဒီထဲက <b>6,430 ခု (54.3%)</b> မှာ IoU ≥ 0.5 ရှိတဲ့ raw detection box မရှိပါ။ ကျန် <b>5,419 ခု (45.7%)</b> မှာ box ရှိပေမယ့် tracking output မရပါ။</p><p>လူသေးသေးနဲ့ ကွယ်နေတဲ့လူတွေကို input သေးရင် detector က မဖမ်းမိနိုင်ပါ။ Input ကြီးလာခြင်းက အသေးစိတ်ပိုမြင်စေနိုင်လို့ ဒီအချက်ကို စမ်းတာပါ။ Box ရှိတဲ့ FN အားလုံးကို tracker နဲ့ ပြန်ကောင်းအောင်လုပ်နိုင်မယ်လို့ မယူဆရပါ—box တစ်ခုက GT လူနှစ်ယောက်နဲ့ ထပ်နိုင်သလို distractor လည်း ဖြစ်နိုင်ပါတယ်။</p></section>'''
    h+='''<section><h2>၃။ မျှတအောင် ဘယ်လို စမ်းသလဲ?</h2><ol><li>Seed သုံးခုရဲ့ ရွေးထားပြီးသား checkpoint ကို fixed ထားပါတယ်။</li><li>Validation: MOT17-09/13 ရဲ့ သတ်မှတ်ထားတဲ့ 636 frames မှာ size သုံးမျိုး × identity scoring နှစ်မျိုး စမ်းပါတယ်။</li><li>Detection AP နဲ့ recall မကျတဲ့ setting ထဲက validation HOTA အမြင့်ဆုံးကို seed တစ်ခုစီအတွက် ရွေးပါတယ်။ Seed 01/03 က identity gamma 0; seed 02 က gamma 0.2 ဖြစ်ပါတယ်။</li><li>ရွေးချယ်မှုကို hash နဲ့ freeze လုပ်ပြီးမှ evaluation: MOT17-02/10 ရဲ့ 625 frames မှာ စမ်းပါတယ်။ Evaluation ရလဒ်နဲ့ ပြန်မရွေးပါ။</li><li>Tracking score floor 0.1, NMS IoU 0.7, motion alpha 1 နဲ့ tracker lifecycle/gates ကို တူတူထားပါတယ်။ GT ကို metrics တွက်တဲ့အချိန်မှာပဲ သုံးပါတယ်။</li></ol><p>Frame တစ်ခုလျှင် shared detector forward တစ်ကြိမ်ပါ။ Input အရွယ်အစားနဲ့အညီ box/ROI/motion context coordinates ကို ပြောင်းထားပါတယ်။</p><img src="validation_resolution.png"><small>Error bars = seed SD; significance confidence interval မဟုတ်ပါ။ HOTA curve က validation size တစ်ခုစီမှာ scoring နှစ်မျိုးထဲက ပိုကောင်းတာ ဖြစ်ပါတယ်။</small></section>'''
    h+='<section><h2>၄။ Evaluation အဖြေ — seed သုံးခု ပျမ်းမျှ</h2><img src="evaluation_comparison.png">'+table(summaries,['setting']+fields)+'''<p>IDF1/HOTA တက်လေ ကောင်းလေ။ FP/FN/IDSW/Frag နည်းလေ ကောင်းလေ။ ဒီတန်းတွေက tracker output metrics ဖြစ်ပြီး detector-only FP/FN နဲ့ မတူပါ။</p><p>Seed တစ်ခုတည်းကို test ပေါ်မှာ ရွေးမပြဘဲ validation နဲ့ ရွေးထားတဲ့ policy ရဲ့ seed သုံးခုရလဒ်ကို အကုန်ပြထားပါတယ်။</p>'''+table(per,['seed','setting','IDF1','HOTA','FP','FN','IDSW','Frag'])+'</section>'
    h+='<section><h2>၅။ Detector ကို သီးခြားစစ်ခြင်း</h2>'+table([dict(setting=name,**vals) for name,vals in [('320 mean',summary['detection_mean_320']),('Selected 640 mean',summary['detection_mean_selected'])]],['setting','custom_AP50','custom_AP50_95','one_to_one_recall','one_to_one_precision'])+'''<p>AP က confidence အစဉ်လိုက် detection ကို GT နဲ့ ချိတ်ပြီး တွက်တဲ့ custom 101-point person AP ဖြစ်ပါတယ်။ AP50:95 က IoU 0.50 ကနေ 0.95 အထိ ပျမ်းမျှပါ။ AP အတွက် score floor 0.001; precision/recall အတွက် 0.1 ကို သုံးပါတယ်။</p><p class="note">MOT distractor preprocessing သုံးထားတဲ့ custom AP ဖြစ်လို့ official COCO AP / Ultralytics mAP နဲ့ တိုက်ရိုက် မနှိုင်းပါနဲ့။ Detector recall က frame အတွင်း box နဲ့ GT ကို one-to-one ချိတ်ထားတာပါ။ Raw candidate ရှိ/မရှိ စစ်တဲ့ permissive coverage နဲ့ မတူပါ။</p></section>'''
    h+=f'''<section><h2>၆။ လက်ရှိ အသုံးပြုဖို့ ရွေးထားတဲ့ candidate</h2><p><b>Seed {seed} • Input 640 • Motion alpha 1 • Identity gamma 0.2</b></p><p>ဒီ seed က validation tracking HOTA အကောင်းဆုံးနဲ့ detector custom AP50:95 အကောင်းဆုံး ဖြစ်လို့ detection/tracking နှစ်ခုအတွက် တူညီတဲ့ checkpoint ရွေးထားပါတယ်။ Test ရလဒ်အရ အကောင်းဆုံး seed ကို ပြန်မရွေးပါ။</p>'''+table([dict(setting='Same checkpoint / 320',**b),dict(setting='Selected / 640',**r)],['setting','IDF1','HOTA','FP','FN','IDSW','Frag'])+f'''<p>Detection recall {float(bd['one_to_one_recall']):.2f}% → {float(rd['one_to_one_recall']):.2f}%။ Custom AP50:95 {float(bd['custom_AP50_95']):.2f} → {float(rd['custom_AP50_95']):.2f} ဖြစ်ပါတယ်။</p><p>Model checkpoint: <code>{html.escape(recommend['checkpoint']['path'])}</code></p><p><a href="recommended_tracking.json">Tracking preset</a> · <a href="recommended_detection.json">Detection preset</a> · <a href="../README.md">Run instructions</a></p></section>'''
    h+='<section><h2>၇။ ကျန်နေသေးတဲ့ ပြဿနာ</h2>'+table(decr,['setting','FN','no_raw_box','raw_box_present'])+'''<p>No raw box ဆိုတာ score ≥ 0.1 post-NMS detection ထဲမှာ GT နဲ့ IoU ≥ 0.5 ရှိတဲ့ box မတွေ့တာပါ။ Raw box present က tracker ဖြေရှင်းနိုင်တဲ့ အတိအကျအရေအတွက် မဟုတ်ပါ။ One-to-one competition၊ confirmation၊ low score နဲ့ occlusion တွေ ပါနိုင်ပါတယ်။</p><p>လူပိုဖမ်းမိလာတာနဲ့ track အရေအတွက်၊ tracking လုပ်ရတဲ့အချိန် ပိုများလာနိုင်လို့ IDSW count တစ်ခုတည်းနဲ့ မဆုံးဖြတ်ပါနဲ့။ IDSW / matched TP ကိုပါ ကြည့်ပါ။</p>'''
    rates=[]
    for name,rows in [('320 mean',base),('Selected mean',selected)]:rates.append(dict(setting=name,IDSW_per_1000_TP=1000*sum(float(x['IDSW']) for x in rows)/sum(float(x['TP']) for x in rows),Frag_per_1000_TP=1000*sum(float(x['Frag']) for x in rows)/sum(float(x['TP']) for x in rows)))
    h+=table(rates,['setting','IDSW_per_1000_TP','Frag_per_1000_TP'])+'''<p>ဒီစမ်းသပ်မှုက resolution ရဲ့ အကျိုးကို ပြပါတယ်။ Identity MLP ကပဲ improvement အားလုံး ဖြစ်စေတယ်လို့ မဆိုနိုင်ပါ။ Seed နှစ်ခုမှာ validation က gamma 0 ကို ရွေးခဲ့ပါတယ်။ Recommended seed 02 မှာလည်း evaluation gamma 0 ရဲ့ HOTA 34.823 က gamma 0.2 ရဲ့ 34.775 ထက် အနည်းငယ် မြင့်ပါတယ်။ ရွေးချယ်မှုကို test ကြည့်ပြီး မပြောင်းထားပါ။</p></section>'''
    h+='<section><h2>၈။ အမြန်နှုန်းနဲ့ လက်တွေ့ video</h2>'+table(tim,['input','experimental_FPS','detector_forward_ms'])+'''<p>FPS က experiment အတွင်း AP NMS ထပ်လုပ်ခြင်း၊ tracking branch နှစ်ခုနဲ့ disk I/O ပါဝင်ပြီး process သုံးခု တစ်ပြိုင်နက် run ထားတာပါ။ Deployment FPS benchmark အဖြစ် မယူပါနဲ့။ 640 က pixel လေးဆရှိပြီး computation/memory ပိုလိုပါတယ်။</p><video controls preload="metadata" poster="before_after_preview.jpg" src="before_after_90frames.mp4"></video><p>Evaluation scene 02 ရဲ့ အစ 90 frames ကို ကြိုသတ်မှတ်ပြီး same checkpoint 320 vs 640 ကို ပြထားပါတယ်။ Run တစ်ခုချင်းရဲ့ ID နံပါတ်တွေ တူဖို့ မလိုပါ။ Video က ဥပမာဖြစ်ပြီး accuracy သက်သေက metrics ဖြစ်ပါတယ်။</p><p><a href="selected_tracking_90frames.mp4">Tracking video</a> · <a href="selected_detection_90frames.mp4">Detection-only video</a></p></section>'''
    h+='''<section><h2>၉။ စစ်ဆေးပြီးသား အချက်များ</h2><ul><li>320 detection caches နဲ့ tracking output အားလုံး V11 နဲ့ အတိအကျ တူပါတယ်။ Validation/evaluation baseline metric 12 rows လည်း ပြန်တူပါတယ်။</li><li>Checkpoint နဲ့ အရင် inference source code မပြောင်းပါ။</li><li>Raw prediction ကို NMS နှစ်ခါကြောင့် မပြောင်းအောင် clone လုပ်ထားပါတယ်။</li><li>Identity counts ကို သီးခြား oracle နဲ့ စစ်ပြီး FN partition ကို native evaluator နဲ့ တိုက်စစ်ထားပါတယ်။</li><li>AP toy tests, geometry tests နဲ့ large-array input preservation စစ်ထားပါတယ်။</li></ul><p>Model runtime ကို upgrade မလုပ်ပါ။ Metrics အတွက် ရှိပြီးသား Python 3.14.7 / NumPy 2.5.4 / SciPy 1.18.1 ကို သုံးထားပါတယ်။ Model runtime NumPy မှာ large array addition က input ကို ပြောင်းစေနိုင်တဲ့ ပြဿနာတွေ့လို့ evaluator ကို သီးခြား runtime နဲ့ စစ်ထားတာပါ။ 320 baseline ပြန်တူခြင်းက runtime ပြောင်းလို့ gain တက်တာမဟုတ်ကြောင်း အထောက်အထားပါ။</p><p><a href="verification.json">Verification</a> · <a href="summary.json">Summary JSON</a> · <a href="evaluation_comparison.csv">Per-seed CSV</a> · <a href="plan.json">Frozen plan</a></p></section>'''
    h+='''<section><h2>၁၀။ Professor ကို ပြောနိုင်တဲ့ Korean script</h2><p lang="ko">교수님, 이번에는 기존에 학습한 공유 YOLOv8n 모델의 가중치를 고정하고 입력 크기만 320, 480, 640으로 바꾸어 검출과 추적을 함께 확인했습니다. 검증 장면에서 설정을 먼저 선택한 뒤 평가 장면에 적용했습니다.</p><p lang="ko">검증 기준으로 선택한 모델에서 IDF1은 24.84에서 39.93으로, HOTA는 24.42에서 34.77로 올랐습니다. FN은 13,026개에서 11,060개로 줄었습니다. 검출 recall도 26.13%에서 48.01%로 올랐습니다. 다만 ID switch와 fragmentation 수는 증가해서 모든 문제가 해결된 것은 아닙니다.</p><p lang="ko">이번 개선은 새로운 학습의 효과가 아니라 입력 해상도를 높인 효과입니다. Identity MLP만의 효과라고 해석하지 않았습니다. 세 seed 결과도 함께 비교했으며, 평가 결과를 보고 모델을 다시 선택하지 않았습니다. 다음에는 설정을 고정한 채 새로운 장면에서 검증하고, 실제 추론 속도와 남아 있는 오매칭 사례를 확인하겠습니다.</p><p>နောက်တစ်ဆင့်က setting ကို မပြောင်းဘဲ မသုံးဖူးသေးတဲ့ scene နဲ့ အပြင်ဘက် video မှာ စမ်းခြင်း၊ deployment speed ကို တစ်ခုတည်း run ပြီး တိုင်းခြင်း၊ ကျန် FN/မှားချိတ်မှုတွေကို case အလိုက် ခွဲခြင်းပါ။ ဒီ model ကို final universal best လို့ သတ်မှတ်ဖို့ မလုံလောက်သေးပါ။</p></section></main></html>'''
    (OUT/'report_my.html').write_text(h)
    print(json.dumps(summary,indent=2));print('REPORT AND VERIFICATION COMPLETE')

if __name__=='__main__':main()
