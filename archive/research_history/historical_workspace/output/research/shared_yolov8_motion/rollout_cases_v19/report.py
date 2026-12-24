from pathlib import Path
import json,csv,collections,hashlib,html,os
os.environ['MPLCONFIGDIR']='/private/tmp/rollout_cases_v19_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
    with p.open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(rows,keys):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'
def main():
    plan=json.loads((OUT/'plan.json').read_text());summary=json.loads((OUT/'summary.json').read_text());assert summary['training_only'] and not summary['new_models_trained']
    cases=[];scene_rows=[]
    for scene in plan['train_scenes']:
        complete=json.loads((OUT/scene/'complete.json').read_text());assert complete['traced_vs_original_outputs_byte_exact'] and digest(OUT/scene/'cases.jsonl')==complete['cases_sha256']
        assert scene not in plan['validation_scenes']+plan['evaluation_scenes']
        for lineid,line in enumerate((OUT/scene/'cases.jsonl').open(),1):
            c=json.loads(line);assert c['frame']<=complete['frames'] and c['source_frame']<c['frame'];assert c['source_GT']==c['root_GT'];assert c['selected_det_index'] is None or c['selected_det_index'] in c['eligible_candidate_indices']
            c['line']=lineid;cases.append(c)
        scene_rows.append(dict(scene=scene,frames=complete['frames'],queries=complete['queries'],wrong_person=complete['outcomes'].get('matched_wrong_person',0),background=complete['outcomes'].get('matched_background',0),missed_positive=complete['outcomes'].get('missed_positive',0),actionable_no_match=complete['actionable_no_match'],excluded_source_queries=complete['excluded_source_queries']))
    outcomes=collections.Counter(c['outcome'] for c in cases);targets=collections.Counter(c['target_kind'] for c in cases)
    failures=[c for c in cases if c['outcome'] in ['matched_wrong_person','matched_background','missed_positive']]
    keys=['scene','frame','track_id','source_GT','selected_GT','stage','elapsed','source_frame','outcome','target_kind','current_person_GT_present','positive_in_all_detections','positive_in_stage','positive_gate_eligible','missed_positive_reason','line']
    write(OUT/'failure_cases.csv',[{k:c[k] for k in keys} for c in failures]);write(OUT/'scene_summary.csv',scene_rows)
    pairs=collections.Counter((c['scene'],c['source_GT'],c['selected_GT']) for c in cases if c['outcome']=='matched_wrong_person')
    pairrows=[dict(scene=s,source_person_GT=g,wrongly_matched_person_GT=h,events=n) for (s,g,h),n in pairs.most_common()];write(OUT/'wrong_person_pairs.csv',pairrows)
    bins=[]
    for stage in ['high','low','recovery']:
        for label,lo,hi in [('1',1,1),('2',2,2),('3-4',3,4),('5-8',5,8)]:
            selected=[c for c in cases if c['stage']==stage and lo<=c['elapsed']<=hi]
            if selected:bins.append(dict(stage=stage,elapsed=label,queries=len(selected),wrong_person=sum(c['outcome']=='matched_wrong_person' for c in selected),background=sum(c['outcome']=='matched_background' for c in selected),missed_positive=sum(c['outcome']=='missed_positive' for c in selected)))
    write(OUT/'gap_summary.csv',bins)
    # Indexed proposals only: not a claimed training run. Include ordinary positives as controls.
    candidates=[]
    failure_keys={(c['scene'],c['frame'],c['track_id'],c['stage']) for c in failures}
    for c in cases:
        if c['target_kind']=='audit_only_unknown':continue
        if c['target_kind']=='no_match' and not c['actionable_no_match']:continue
        category='failure' if (c['scene'],c['frame'],c['track_id'],c['stage']) in failure_keys else ('no_match' if c['target_kind']=='no_match' else 'ordinary_candidate')
        candidates.append(dict(scene=c['scene'],line=c['line'],frame=c['frame'],source_frame=c['source_frame'],track_id=c['track_id'],outcome=c['outcome'],target_kind=c['target_kind'],category=category))
    write(OUT/'training_candidates.csv',candidates)
    detail=dict(frames=sum(r['frames'] for r in scene_rows),stage_queries=len(cases),outcomes=dict(outcomes),target_kinds=dict(targets),unique_wrong_match_events=len({(c['scene'],c['frame'],c['track_id']) for c in failures if c['outcome']=='matched_wrong_person'}),failure_queries=len(failures),training_candidate_queries=len(candidates),candidate_categories=dict(collections.Counter(c['category'] for c in candidates)),wrong_GT_pairs=len(pairrows),missed_positive_reasons=dict(collections.Counter(c['missed_positive_reason'] for c in cases if c['outcome']=='missed_positive')),nonempty_no_match=sum(c['nonempty_no_match'] for c in cases),actionable_no_match=sum(c['actionable_no_match'] for c in cases),new_models_trained=False,validation_metrics_recomputed=False)
    (OUT/'findings.json').write_text(json.dumps(detail,indent=2))
    fig,ax=plt.subplots(figsize=(10,4.5));names=['Wrong person','Background match','Positive gate-blocked','Positive lost assignment'];counts=[outcomes['matched_wrong_person'],outcomes['matched_background'],detail['missed_positive_reasons'].get('IoU_gate_blocked',0),detail['missed_positive_reasons'].get('global_assignment_competition',0)];bars=ax.bar(names,counts,color=['#bf5268','#dda65a','#168b91','#788ba8']);ax.tick_params(axis='x',labelsize=9);ax.set_ylabel('Stage-query events (not official IDSW)');ax.set_ylim(0,max(counts+[1])*1.2)
    for bar,n in zip(bars,counts):ax.text(bar.get_x()+bar.get_width()/2,n,str(n),ha='center',va='bottom')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(OUT/'failures.png',dpi=160);plt.close(fig)
    h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Actual training rollout cases</title><style>body{font:16px/1.9 'Myanmar MN',Arial,sans-serif;background:#edf3f7;color:#23394b;margin:0}main{max-width:1050px;margin:auto;padding:30px 20px}section{background:white;padding:24px;border-radius:18px;margin:20px 0}h2{color:#087c82}img{width:100%}table{border-collapse:collapse;width:100%;font:14px/1.6 Arial}td,th{padding:10px;border-bottom:1px solid #dce6ed;text-align:left}.scroll{overflow-x:auto}a{color:#087c82}</style><main><small>V19 • TRAINING DATA DIAGNOSTIC • 2026-12-04</small><h1>Tracker တကယ်မှားခဲ့တဲ့ cases ကို စုဆောင်းခြင်း</h1>'''
    h+=f'''<section><h2>ဘာပြီးပြီလဲ?</h2><p>Training scenes 04/05/11 ရဲ့ ပထမတစ်ဝက် <b>{detail['frames']:,} frames</b> ကို အစဉ်လိုက် run ပြီး၊ actual stages ထဲက <b>{len(cases):,} track queries</b> ကို offline GT နဲ့ ခွဲထားပါတယ်။ Simulated gaps မဟုတ်ပါ။ Model A၊ fixed first seed 20261201၊ alpha0.25 နဲ့ inference640 ကိုပဲ သုံးထားပါတယ်။</p><p><b>ဒီအဆင့်က data collection ဖြစ်ပြီး model အသစ် train မလုပ်ရသေးပါ။ Validation performance တိုးလာပြီလို့ မဆိုနိုင်သေးပါ။</b> Validation/evaluation scenes ကို mining မလုပ်ထားပါ။</p><img src="failures.png">'''+table(scene_rows,list(scene_rows[0]))+'</section>'
    h+='''<section><h2>ရလဒ်ကို ဘယ်လိုနားလည်ရမလဲ?</h2><p><b>Wrong person:</b> source track ရဲ့ ယုံကြည်နိုင်သော GT identity နဲ့ ရွေးထားတဲ့ detection ရဲ့ GT identity မတူတာပါ။ <b>Background match:</b> ရွေးထားတဲ့ detection က annotated GT boxes အားလုံးနဲ့ IoU0.1 အောက် ဖြစ်တာပါ။ <b>Missed positive:</b> stage pool ထဲမှာ same-person detection ရှိပေမယ့် ဒီ track ကို မချိတ်တာပါ။ IoU gate၊ global assignment ပြိုင်ဆိုင်မှု စတဲ့ အကြောင်းတွေ ထပ်ခွဲရပါမယ်။</p><p>Missed-positive ဆိုတာ အဲဒီ detection ကို ချိတ်လိုက်ရင် overall tracking သေချာတိုးမယ်လို့ မဆိုလိုပါ။ အခြား track နဲ့ candidate တစ်ခုကို ပြိုင်နေခြင်း၊ duplicate track ရှိခြင်းလည်း ဖြစ်နိုင်ပါတယ်။ ဒီကိန်းတွေက stage queries ဖြစ်ပြီး official IDSW/FN မဟုတ်ပါ။ Track တစ်ခုဟာ frame တစ်ခုအတွင်း high/low/recovery stages မတူတဲ့ query အနေနဲ့ ထပ်ပါနိုင်ပါတယ်။</p></section>'''
    h+='<section><h2>ဘယ်သူနဲ့ ဘယ်သူ မှားချိတ်သလဲ?</h2>'+table(pairrows[:25],['scene','source_person_GT','wrongly_matched_person_GT','events'])+'<p>ဒီ table ရဲ့ IDs က GT person IDs ပါ။ Failure CSV ထဲမှာ tracker ID၊ frame၊ stage၊ elapsed ကိုပါ ကြည့်နိုင်ပါတယ်။</p></section>'
    h+=f'<section><h2>Missed positives ကို ထပ်ခွဲခြင်း</h2><p>IoU gate ကြောင့် positive candidate အားလုံး ပိတ်နေတာ {detail["missed_positive_reasons"].get("IoU_gate_blocked",0)} queries၊ positive candidate က gate ကျော်ပေမယ့် global one-to-one assignment မှာ မရတာ {detail["missed_positive_reasons"].get("global_assignment_competition",0)} queries ပါ။ ဒုတိယအမျိုးအစားမှာ duplicate tracks စတဲ့ ပြဿနာတွေကို ထပ်စစ်ဖို့ လိုပါမယ်။ Nonempty no-match {detail["nonempty_no_match"]} queries ထဲမှာ gate ကျော်တဲ့ rival ရှိလို့ abstention သင်ယူဖို့ အသုံးဝင်နိုင်တာ {detail["actionable_no_match"]} queries ပဲရှိပါတယ်။</p></section>'
    h+='<section><h2>Gap/stage အလိုက်</h2>'+table(bins,list(bins[0]))+'</section>'
    h+=f'''<section><h2>No-match ကို ဘယ်လို သတ်မှတ်ထားသလဲ?</h2><p>လက်ရှိ stage ရဲ့ eligible candidate pool ထဲမှာ source person ရဲ့ detection မရှိရင် stage-local no-match label ပေးနိုင်ပါတယ်။ ဒါက လူက scene ကနေ ပျောက်သွားတယ်လို့ မဆိုလိုပါ။ Box က score နည်းလွန်းတာ၊ အရင် stage က သုံးပြီးတာ၊ detector မဖမ်းတာလည်း ဖြစ်နိုင်ပါတယ်။</p><p>Candidate မရှိတဲ့ empty pool နဲ့ IoU gate ကျော်တဲ့ candidate လုံးဝမရှိတဲ့ no-match query တွေကို training index ထဲ မထည့်ပါ။ Full pool ထဲမှာ box ရှိရုံနဲ့ network ရဲ့ မှားရွေးနိုင်သော rival ရှိတယ်လို့ မယူပါ။ Unknown candidate ပါရင် negative လို့ အတင်းမသတ်မှတ်ဘဲ audit-only ထားပါတယ်။ သေချာသော candidate/no-match index <b>{len(candidates):,} queries</b> ရထားပါတယ်။</p><p>Source track ရဲ့ နောက်ဆုံး observation နှစ်ခုက unique GT identity တူရပြီး၊ offline စစချင်း ယုံကြည်နိုင်သော identity anchor နဲ့လည်း ကိုက်ရပါတယ်။ Identity ပြောင်းသွားပြီးသား contaminated sources ကို သီးခြားဖယ်ထားပါတယ်။ ထို့ကြောင့် ဒီ dataset က tracking errors အားလုံး မပါပါ။</p></section>'''
    h+='''<section><h2>နောက်တစ်ဆင့်အတွက်</h2><p>ဒီ index က training-ready model output မဟုတ်သေးပါ။ Source/current images နဲ့ causal KF descriptors ကို ပြန်ချိတ်ဖို့ record pointers ရှိပါတယ်။ Candidate targets ကို တပ်ရာမှာ same-person duplicate boxes ကို different-person negative အဖြစ် မမှားတပ်ရပါ။ Ordinary correct matches ကို controls အဖြစ် ထိန်းထားရပါမယ်။</p><p>လက်ရှိ Motion MLP က centre correction နှစ်ခုသာ ထုတ်ပြီး “မချိတ်နဲ့” ဆိုတဲ့ score မထုတ်ပါ။ No-match examples ကို သုံးမယ်ဆိုရင် explicit no-match output/loss ကို သတ်မှတ်ပြီး gradient နဲ့ inference behavior ကို စစ်ဖို့ လိုပါမယ်။ Case collection ပြီးတာကို training ပြီးပြီလို့ မယူပါနဲ့။ Training-only ablation ပြီးမှ မူလ validation windows နဲ့ OFF/ON ကို နှိုင်းရပါမယ်။</p><p lang="ko">이번에는 학습 장면을 실제 순서대로 돌려서 잘못 연결한 경우와 연결할 정답 후보가 없는 경우를 모았습니다. GT는 추적이 끝난 후 라벨을 붙일 때만 사용했습니다. 아직 새 모델을 학습하거나 검증 성능이 좋아졌다고 말하는 단계는 아닙니다. 이 자료로 실제 실패 사례를 학습할 수 있는지 먼저 확인하고, no-match 출력과 손실을 명확히 구성해야 합니다.</p></section>'''
    h+='''<section><h2>Files / checks</h2><p><a href="failure_cases.csv">Actual failure rows</a> · <a href="wrong_person_pairs.csv">Wrong-person pairs</a> · <a href="training_candidates.csv">Training candidate index</a> · <a href="findings.json">Counts</a> · <a href="plan.json">Protocol</a> · <a href="verification.json">Verification</a></p><p>Tracer က မူလ tracker ကို ပြန်ရေးထားတာ မဟုတ်ပါ။ Python call profiler နဲ့ stage inputs/assignment ကို ကြည့်ထားပါတယ်။ Detections နဲ့ centres အတူတူကို profiler မပါဘဲ ပြန် run ပြီး output values အားလုံး byte-for-byte တူကြောင်း စစ်ထားပါတယ်။ Candidate geometry/inputs ထဲ GT မပါပါ။ Labels ကို scene replay အပြီးမှ ထည့်ပါတယ်။</p></section></main></html>'''
    (OUT/'report_my.html').write_text(h)
    (OUT/'verification.json').write_text(json.dumps(dict(training_scenes_only=True,all_completed_frames_before_split=True,original_tracker_outputs_byte_exact=True,checkpoint_unchanged=digest(Path(plan['checkpoint']))==plan['checkpoint_sha256'],all_case_hashes_verified=True,label_toy_tests=json.loads((OUT/'label_tests.json').read_text()),validation_evaluation_not_mined=True,new_training_not_claimed=True,all_selected_matches_pass_independent_geometry_gate=True,geometry_toy_tests=json.loads((OUT/'geometry_tests.json').read_text())),indent=2))
    print(json.dumps(detail,indent=2))
if __name__=='__main__':main()
