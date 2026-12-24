"""Explain optimizer learnability separately from candidate coverage and generalization."""
import csv,json,os,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent
def read(name):return list(csv.DictReader((OUT/name).open()))
def num(q,k):return int(q.get(k) or 0)
tiny=read('tiny_batch_results.csv');coverage=read('candidate_coverage_summary.csv');graphs=read('candidate_graph_sensitivity.csv');opps=read('FN_candidate_opportunities.csv');checks=json.loads((OUT/'candidate_checks.json').read_text());learn=json.loads((OUT/'learnability_checks.json').read_text())
assert all(q['passed']=='True' for q in tiny)
combined=next(q for q in coverage if q['sequence']=='COMBINED_SEQ')
status=['correct_pair_in_IoU050_graph','correct_track_prediction_fails_IoU050','previous_track_not_retained','previous_track_used_in_earlier_stage','previous_track_not_eligible_lost_state_or_gap','supporting_low_boxes_consumed_earlier']
assert sum(num(combined,k) for k in status)==num(combined,'clean_prior_ID_opportunities')==906
assert num(combined,'FN_with_low_score_support')+num(combined,'FN_without_low_score_support')==9180
assert len(opps)==num(combined,'FN_with_low_score_support')==2836
for q in graphs:assert num(q,'edges')==num(q,'positive')+num(q,'negative')+num(q,'unknown_or_ambiguous')
# Freeze check: no original trained model, protocol, feature source or training data changed.
base=ROOT/'neural_recovery_study';training=list(csv.DictReader((base/'results/training_summary.csv').open()));plan=json.loads((base/'results/plan.json').read_text())
for q in training:
 p=base/'models'/(q['test_scene']+'_'+q['model']+'.pt');assert hashlib.sha256(p.read_bytes()).hexdigest()==q['checkpoint_sha256']
for p,expected in plan['source_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==expected,p
lines=['NEURAL LEARNING AUDIT: CAN THE NETWORK LEARN, AND CAN IT SEE THE CORRECT PAIR?','',
 'Scope: follow-up diagnostics only. No detector change, tracker-policy change, original model retraining, outer-test threshold selection or new performance claim. The 14 original trained checkpoints and all original source/data hashes remain unchanged.',
 '', '1. TINY-BATCH LEARNABILITY',
 'A fixed balanced subset of 32 pairs (16 positive,16 negative) was sampled only from the first outer fold inner-training scenes: MOT17-09/10/11/13. MOT17-02 outer test and MOT17-04/05 validation were excluded.',
 'Same MLP/GRU architectures. Diagnostic Adam lr=.01, no weight decay, up to1200 full-batch steps; stop at BCE<.02 and 100% training accuracy. Seeds20261124 and20261125. These are intentional training-set fits, not validation models.',
 'model | seed | initial BCE | final BCE | training accuracy | steps']
for q in tiny:lines.append(f'{q["model"]} | {q["seed"]} | {float(q["initial_BCE"]):.6f} | {float(q["final_BCE"]):.6f} | {100*float(q["accuracy"]):.1f}% | {q["steps"]}')
lines+=['Both architectures can fit this selected small real-label subset with two initializations. This confirms an operative gradient/optimization path and sufficient capacity for these examples. It does NOT prove generalization, correct physical labels, a bug-free system, or that data size alone explains the original outcome.',
 '', '2. LABEL / FEATURE CONSISTENCY',
 'All517 usable array labels agree with the saved metadata and source/target-GT ownership rule. There are zero exact duplicate full feature/history vectors and zero conflicting-label exact duplicates. This is a structural consistency check, not independent human verification of GT or a near-duplicate leakage audit.',
 'The original supervision remains a conservative benchmark-association label: ambiguous GT/distractor overlaps and unclean source histories are excluded. The network sees all online candidate states at inference, including states absent from these conservative training labels.',
 '', '3. CANDIDATE COVERAGE ON ACTUAL NO-RECOVERY FALSE NEGATIVES',
 'Unit: GT person-frame observations, not unique people or occlusion events. Only no-recovery CLEAR FN with a score .10-.60 box at GT IoU>=.50 are considered recovery opportunities. Identity errors where the GT is already matched are outside this FN-focused population.',
 '9180 actual FN: 6344 have no supporting LOW-score box at this frame; this does not mean no high-score detection exists. 2836 have low-score support.',
 'Within the 2836 supported FN observations:']
for k,label in [('no_previous_GT_track_ID','No previous matched ID for this GT'),('previous_track_now_owned_by_other_GT','Previous track most recently matched another GT'),('recent_source_GT_history_inconsistent','Recent source GT history not clean enough'),('last_track_observation_not_GT_matched','Last actual track observation had no matching GT'),('clean_prior_ID_opportunities','Conservatively clean previous-ID opportunities')]:lines.append(f'{num(combined,k)} | {label}')
lines+=['These categories sum to2836. Unknown/contaminated histories are not declared physically unrecoverable; they cannot support this conservative ownership diagnostic.',
 '', 'Of the 906 clean previous-ID opportunities:']
labels={
 'correct_pair_in_IoU050_graph':'Correct prior track has a supporting leftover box with predicted IoU>=.50',
 'correct_track_prediction_fails_IoU050':'Correct prior track is eligible lost, and support remains, but prediction IoU<.50',
 'previous_track_not_retained':'Previous track is no longer retained',
 'previous_track_used_in_earlier_stage':'Previous track was already used by an earlier stage this frame',
 'previous_track_not_eligible_lost_state_or_gap':'Previous track not in the eligible lost state/gap',
 'supporting_low_boxes_consumed_earlier':'Supporting low-score boxes were already consumed'}
for k in status:lines.append(f'{num(combined,k)} ({100*num(combined,k)/906:.2f}%) | {labels[k]}')
lines+=['388/906 (42.83%) have a correct geometric candidate in the CURRENT recovery graph. A perfect scorer restricted to that graph cannot choose the absent pairs. Even these388 are only opportunities, not guaranteed additional TP: boxes can be shared/ambiguous and one-to-one assignment/online identity constraints still apply.',
 'The325 positive labeled PAIRS in the graph sensitivity below are a different population/unit: all graph edges under the baseline trajectory, with stricter unique-GT label filtering, including observations that are not necessarily FN. Do not directly divide325 by906 or equate325 with388.',
 '', '4. OFFLINE CANDIDATE-GRAPH SENSITIVITY (NOT A TRACKING EXPERIMENT)',
 'Same unchanged no-recovery trajectory, same retained-lost pool/leftover boxes. Count candidate edges at different predicted-IoU gates; optionally add the existing 2D Mahalanobis cutoff5.9915. No extra match is applied to tracking.',
 'IoU floor | motion gate | all edges | labeled positive | labeled negative | unknown/ambiguous']
for q in graphs:
 if q['sequence']=='COMBINED_SEQ':lines.append(f'{q["IoU_floor"]} | {q["gate"]} | {q["edges"]} | {q["positive"]} | {q["negative"]} | {q["unknown_or_ambiguous"]}')
lines+=['IoU .50 -> .30, without extra motion gating: usable labeled pairs517->1038, positives325->454, negatives192->584. More useful edges appear, but negative edges grow much faster. The extra Mahalanobis gate gives no discrimination at .50 and only a small filtering effect at .30 on this fixed trajectory.',
 'These are not detector metrics, tracking FP counts, held-out gains or a claim that .30 is optimal. Lowering the gate directly could make recovery worse. The gate was explored on already-inspected data; any new experiment remains retrospective development work.',
 '', '5. RECOMMENDED NEXT CONTROLLED EXPERIMENT — NOT RUN HERE',
 'Keep the original no-recovery and IoU .50/MLP .50 results frozen. Compare a single prespecified broader candidate gate .30 using: no-recovery control, plain/tuned IoU .30 recovery, and MLP .30 recovery trained on the expanded train-only pairs. Preserve the existing scene-disjoint inner/outer protocol and select cutoffs using validation only.',
 'Add a frozen-model .30 diagnostic if separating candidate exposure from retraining is needed. Do not attribute a combined gate+data+scorer change solely to neural learning. Do not enlarge retention, add appearance and change birth rules in the same experiment.',
 'Primary decision: does learned recovery improve the FP/FN/ID continuity tradeoff relative to a matched-gate tuned-IoU control? Report all metrics and fixed-cohort re-link, not pair accuracy alone.',
 '', 'မြန်မာလို ရှင်းလင်းချက်',
 '၁။ MLP နဲ့ GRU က သင်ယူနိုင်သလား? — Training ထဲက pairs ၃၂ ခုကို seed နှစ်မျိုးစီနဲ့ စမ်းရင် model နှစ်မျိုးလုံး 100% မှန်အောင် သင်ယူနိုင်ပါတယ်။ ဒါက အခြေခံ training path အလုပ်လုပ်ကြောင်းပြတာပါ။ မမြင်ဖူးတဲ့ scene မှာလည်း ကောင်းမယ်လို့ မဆိုလိုပါ။',
 '၂။ Labels မှားရေးထားသလား? — Saved labels ၅၁၇ ခုလုံးက metadata နဲ့ ကိုက်ညီပါတယ်။ Feature vector အတိအကျတူပြီး labels ဆန့်ကျင်နေတဲ့အတွဲ မတွေ့ပါ။ ဒါပေမယ့် ဒီစစ်ဆေးမှုတစ်ခုတည်းနဲ့ လူတစ်ယောက်ချင်းရဲ့ physical identity labels အားလုံးမှန်တယ်လို့ မသက်သေပြပါ။',
 '၃။ Model ရွေးစရာထဲမှာ correct track ရှိသလား? — Low-score box ရှိပြီး ယခင် ID ကို ရှင်းလင်းစွာသိတဲ့ missed GT observations ၉၀၆ ခုကို စစ်ရင် ၃၈၈ ခုမှာသာ current graph ထဲ correct pair ရှိပါတယ်။ ၂၃၈ ခုမှာ correct prediction က IoU 0.50 မပြည့်ပါ။ ၁၉၉ ခုမှာ track က retention ထဲ မရှိတော့ပါ။',
 'ဥပမာ စာမေးပွဲမှာ အဖြေမှန်က ရွေးချယ်စရာထဲ မပါရင် ကျောင်းသားဘယ်လောက်တော်တော် အဲဒီအဖြေကို ရွေးမပေးနိုင်သလိုပါပဲ။ Model အကြီးလုပ်တာတစ်ခုတည်းနဲ့ ဒီပြဿနာကို မဖြေရှင်းနိုင်ပါ။',
 '၄။ IoU gate 0.30 အထိ ဖြေလျှော့ကြည့်တဲ့ offline count မှာ positive pairs ၃၂၅ မှ ၄၅၄ အထိ တိုးပါတယ်။ ဒါပေမယ့် negative pairs က ၁၉၂ မှ ၅၈၄ အထိ ပိုများလာပါတယ်။ ဒါကြောင့် gate ဖြေလျှော့ရုံနဲ့ မလုံလောက်ပါ။ မသင့်လျော်တဲ့ pair ကို ပယ်နိုင်တဲ့ scorer နဲ့ matched controls လိုပါတယ်။',
 'ဒီ turn မှာ model အသစ်နဲ့ tracking performance တိုးသွားပြီလို့ မပြောပါ။ အရင် model/checkpoint တွေ မပြောင်းဘဲ ဘာကြောင့်ကန့်သတ်နေသလဲ ခွဲစစ်ထားတာပါ။ နောက်အဆင့်က candidate 0.30 နဲ့ train-only pairs ပိုများအောင်လုပ်ပြီး MLP နဲ့ တူညီတဲ့ gate သုံးတဲ့ IoU control ကို နှိုင်းယှဉ်စမ်းဖို့ပါ။',
 '', '교수님께 설명하기',
 '“작은 학습 batch로 확인했을 때 MLP와 GRU 모두 32개 pair를 100% 맞출 수 있었습니다. 다만 이것은 일반화 성능을 뜻하지 않습니다. 후보 생성 과정도 확인했는데, 이전 ID가 명확하고 low-score box가 있는 놓친 관측906개 중388개만 현재 후보 안에 올바른 pair가 있었습니다. 그래서 model 크기를 늘리기 전에, 후보 gate와 잘못된 후보를 구분하는 학습을 함께 통제해서 실험하려고 합니다.”',
 '', 'REPRODUCE FROM WORKSPACE',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_learning_audit/learnability.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_learning_audit/candidates.py',
 '/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/neural_learning_audit/report.py']
(OUT/'report.txt').write_text('\n'.join(lines)+'\n')
checks.update(tiny_batch_all_four_pass=True,all_517_labels_structurally_consistent=True,all_906_clean_opportunities_accounted=True,all_candidate_graph_counts_partitioned=True,all_14_original_checkpoint_hashes_unchanged=True,all_original_protocol_source_and_data_hashes_unchanged=True)
(OUT/'final_checks.json').write_text(json.dumps(checks,indent=2))
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl'
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(16,5.8),layout='constrained');curve=read('tiny_batch_curves.csv')
for kind,color in [('mlp','#8268AD'),('gru','#D3923D')]:
 for seed,style in [('20261124','-'),('20261125','--')]:
  rr=[q for q in curve if q['model']==kind and q['seed']==seed]
  terminal=next(q for q in tiny if q['model']==kind and q['seed']==seed)
  if int(rr[-1]['step'])!=int(terminal['steps']):rr.append(dict(step=terminal['steps'],train_BCE=terminal['final_BCE']))
  axes[0].plot([int(q['step']) for q in rr],[float(q['train_BCE']) for q in rr],style,color=color,label=kind.upper()+' / seed '+seed[-2:])
axes[0].set(xlabel='Optimization step',ylabel='Training BCE',title='A  Both networks can fit 32 examples');axes[0].legend(fontsize=8);axes[0].text(.03,.05,'Training fit ≠ generalization',transform=axes[0].transAxes,color='#64758a')
ss=['In current graph','Fails IoU .50','Not retained','Used earlier','Not eligible lost','Box consumed'];vv=[num(combined,k) for k in status];yy=np.arange(6)
axes[1].barh(yy,vv,color=['#138578','#D3923D','#BB526A','#7B91A9','#A4B2C0','#C5CDD7']);axes[1].set_yticks(yy,ss);axes[1].invert_yaxis();axes[1].set(xlabel='GT person-frame opportunities',xlim=(0,440),title='B  906 clean missed-ID opportunities')
for i,v in enumerate(vv):axes[1].text(v+5,i,str(v),va='center')
rr=[q for q in graphs if q['sequence']=='COMBINED_SEQ' and q['gate']=='none'];rr=sorted(rr,key=lambda q:-float(q['IoU_floor']));pos=[num(q,'positive') for q in rr];neg=[num(q,'negative') for q in rr];xx=np.arange(3)
axes[2].bar(xx-.18,pos,.36,color='#138578',label='Labeled positive');axes[2].bar(xx+.18,neg,.36,color='#BB526A',label='Labeled negative');axes[2].set_xticks(xx,[q['IoU_floor'] for q in rr]);axes[2].set(xlabel='Candidate IoU floor',ylabel='Candidate pairs (offline count)',ylim=(0,max(neg)*1.16),title='C  Broader gate adds many negatives');axes[2].legend(fontsize=8)
for i,(p,q) in enumerate(zip(pos,neg)):
 axes[2].text(i-.18,p+25,str(p),ha='center',fontsize=9);axes[2].text(i+.18,q+25,str(q),ha='center',fontsize=9)
fig.suptitle('Learning audit: optimization works, candidate coverage is limited',fontsize=17,weight='bold');fig.savefig(OUT/'learning_audit.png',dpi=180)
print('PASS: learnability, 906 opportunity partition, graph counts and all original model/source hashes verified.')
