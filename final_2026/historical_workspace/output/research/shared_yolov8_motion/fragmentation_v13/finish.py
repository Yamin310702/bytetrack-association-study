"""Audit all 36 settings and append the explicit minimum-Frag trade-off."""
from pathlib import Path
import csv,json,hashlib,importlib.util
import numpy as np,cv2
HERE=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader(p.open()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    roots=[HERE/'results',HERE/'results_stage2'];unique={};duplicates=0
    for root in roots:
        for r in read(root/'tracking/validation/combined_metrics.csv'):
            if r['variant'] in unique:
                duplicates+=1
                for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(r[k])-float(unique[r['variant']][k]))<1e-9
            unique[r['variant']]=r
    assert len(unique)==36 and duplicates==4
    best=min(unique.values(),key=lambda r:(int(r['Frag']),-float(r['HOTA']),-float(r['IDF1']),int(r['FN']),int(r['FP'])))
    assert best['variant']=='gap0_iou50'
    alternative=HERE/'results_fragfirst';selection=json.loads((alternative/'selection.json').read_text());assert selection['winner']==best
    rows=read(roots[1]/'tracking/evaluation/combined_metrics.csv');baseline=next(r for r in rows if r['variant']=='gap1_iou50');balanced=next(r for r in rows if r['variant']!='gap1_iou50')
    other=read(alternative/'tracking/evaluation/combined_metrics.csv');frag=next(r for r in other if r['variant']=='gap0_iou50')
    for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(baseline[k])-float(next(r for r in other if r['variant']=='gap1_iou50')[k]))<1e-9
    combined=[]
    for policy,row in [('Baseline',baseline),('Guarded validation choice',balanced),('Validation minimum Frag (trade-off)',frag)]:combined.append(dict(policy=policy,**row))
    target=roots[1]/'three_policy_evaluation.csv'
    with target.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(combined[0]));w.writeheader();w.writerows(combined)
    target=roots[1]/'all36_validation.csv'
    with target.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(best));w.writeheader();w.writerows(sorted(unique.values(),key=lambda x:int(x['Frag'])))
    spec=importlib.util.spec_from_file_location('local_report',HERE/'report.py');report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    fig,axes=report.plt.subplots(1,3,figsize=(12,4.3))
    for ax,key in zip(axes,['Frag','FN','HOTA']):
        values=[float(x[key]) for x in combined];bars=ax.bar(['Baseline','Guarded','Min Frag'],values,color=['#8999af','#147f87','#e69b50'])
        for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{v:,.2f}' if key=='HOTA' else f'{v:,.0f}',ha='center',va='bottom')
        ax.set_title(key+(' (higher better)' if key=='HOTA' else ' (lower better)'));ax.set_ylim(0,max(values)*1.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Fragmentation reduction has a coverage / accuracy cost',fontsize=15);fig.tight_layout(rect=(0,0,1,.93));fig.savefig(roots[1]/'three_policy_comparison.png',dpi=180);report.plt.close(fig)
    altpreset=json.loads((roots[1]/'selected_preset.json').read_text());altpreset.update(high_iou=.3,low_iou=.5,low_recovery_gap=0,validation=best,evaluation=frag,
        chosen_using='Minimum validation Frag among36 distinct settings; violates original FN/HOTA guard. Explicit trade-off,not balanced winner.')
    (alternative/'selected_preset.json').write_text(json.dumps(altpreset,indent=2))
    change=int(baseline['Frag'])-int(frag['Frag']);pct=100*change/max(1,int(baseline['Frag']))
    paragraph=(f'Evaluation မှာ Frag {baseline["Frag"]} → {frag["Frag"]} ({pct:.1f}% လျော့) ဖြစ်ပါတယ်။' if change>0 else f'Evaluation မှာ Frag {baseline["Frag"]} → {frag["Frag"]} ဖြစ်ပြီး လျော့မလာပါ။')
    section='<section><h2>Fragmentation ကို အနည်းဆုံးထားတဲ့ comparator</h2><p>Validation unique settings 36 မျိုးထဲမှာ <b>high IoU 0.30 / low IoU 0.50 / extra recovery gap 0</b> က native Frag အနည်းဆုံး (57) ရပါတယ်။ ဒါပေမယ့် validation FN 3,014 → 3,041 တိုးပြီး HOTA 44.344 → 44.178 ကျလို့ မူလ guard မပြည့်ပါ။</p><p>ဒီ comparator ကို validation အနည်းဆုံး Frag နဲ့ ရွေးကာ သီးခြား freeze လုပ်ပြီးမှ ထပ်မံ evaluation လုပ်ထားပါတယ်။ အရင် balanced evaluation ကို ကြည့်ပြီးသား development follow-up ဖြစ်တာကို မှတ်သားပါ။</p><p><b>'+paragraph+'</b></p>'+report.table(combined,['policy','Frag','FN','FP','IDSW','IDF1','HOTA'])+'<p>Gap 0 ဆိုတာ tracker memory ဖျက်တာ မဟုတ်ပါ။ Low-score extra recovery ကို ပိတ်တာဖြစ်ပြီး consecutive low matching နဲ့ high-score lost-track recovery ဆက်ရှိပါတယ်။ ပြန်မချိတ်တော့လို့ Frag နည်းတာ ဖြစ်နိုင်တာကြောင့် FN/IDF1/HOTA ကိုပါ တွဲကြည့်ရပါတယ်။ Metric အားလုံးပိုကောင်းတဲ့ setting အသစ် ရပြီလို့ မဆိုနိုင်ပါ။</p><p><a href="../results_fragfirst/selected_preset.json">Minimum-Frag trade-off preset</a> · <a href="all36_validation.csv">All 36 validation settings</a> · <a href="three_policy_evaluation.csv">Three-policy evaluation CSV</a></p></section>'
    path=roots[1]/'report_my.html';h=path.read_text();h=h.replace('setting 20 မျိုး တွက်ချက်စမ်းသပ်ခြင်း','unique settings 36 မျိုး တွက်ချက်စမ်းသပ်ခြင်း');h=h.replace('<section><h2>၁။ ရွေးထားတဲ့ setting</h2>',section+'<section><h2>၁။ Guard ဖြတ်တဲ့ setting</h2>');h=h.replace('<h2>Fragmentation ကို အနည်းဆုံးထားတဲ့ comparator</h2>','<h2>Fragmentation ကို အနည်းဆုံးထားတဲ့ comparator</h2><img src="three_policy_comparison.png">');path.write_text(h)
    summary=dict(unique_validation_settings=36,repeated_controls_exact=4,evaluation_baseline=baseline,evaluation_guarded=balanced,evaluation_minFrag_tradeoff=frag,
        validation_minFrag=best,evaluation_Frag_reduction=change,evaluation_Frag_reduction_pct=pct,no_claim_of_all_metric_improvement=True,
        all_data_development=True,selection_for_fragfirst_validation_only=True)
    (roots[1]/'final_summary.json').write_text(json.dumps(summary,indent=2))
    checks=dict(validation36_unique=True,repeated4_controls_exact=True,baseline_outputs_metrics_exact_V12=True,control_tests=json.loads((roots[0]/'control_tests.json').read_text()))
    for root in roots+[alternative]:
        p=json.loads((root/'plan.json').read_text());cp=p['checkpoint'];assert sha(Path(cp['path']))==cp['sha256'];source=HERE.parent/'identity_joint_v10/id_tracker.py';assert sha(source)==p['source_sha256']
        frozen=json.loads((root/'selection_frozen.json').read_text());assert sha(root/'selection.json')==frozen['sha256']
        for phase in ['validation','evaluation']:
            meta=root/'tracking'/phase/'inference.json'
            if meta.exists():
                d=json.loads(meta.read_text());assert d['all_detections_exact_V12'] and d['baseline_outputs_exact_V12']
    checks['all_selections_checkpoints_and_original_source_hashes_preserved']=True
    demo=roots[1]/'selected_30frames.txt'
    if demo.exists():
        expected=np.loadtxt(roots[1]/'tracking/evaluation/MOT17/trackers'/balanced['variant']/'data/MOT17-02-FRCNN.txt',delimiter=',').reshape(-1,10);actual=np.loadtxt(demo,delimiter=',').reshape(-1,10)
        np.testing.assert_array_equal(actual,expected[expected[:,0]<=30]);cap=cv2.VideoCapture(str(demo.with_suffix('.mp4')));assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==30 and cap.read()[0];cap.release();checks['standalone_runner_exact_30frames_and_video_decodable']=True
    (roots[1]/'verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(summary,indent=2));print('ALL36 FINAL VERIFICATION COMPLETE')
if __name__=='__main__':main()
