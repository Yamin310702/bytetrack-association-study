from pathlib import Path
import json,csv,statistics,html,os
os.environ['MPLCONFIGDIR']='/private/tmp/scene_balance_report_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent/'five_position_mlp_v24/results'
def read(p):return list(csv.DictReader(p.open()))
def table(rows,keys):
 def fmt(v):
  try:
   x=float(v);return f'{x:,.4f}' if not x.is_integer() else f'{x:,.0f}'
  except (ValueError,TypeError):return html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r.get(k,''))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'
def main():
 policy=json.loads((OUT/'scene_weights.json').read_text());old=read(BASE/'prediction_metrics.csv');new=read(OUT/'prediction_metrics.csv');training=read(OUT/'training_comparison.csv');tracking=read(OUT/'tracking_comparison.csv');scene=read(OUT/'scene_regression.csv');original_scenes=read(HERE.parent/'five_position_diagnosis_v25/results/regression_buckets.csv');scenes=[];fits=[];n=sum(policy['counts'].values());weights=[]
 for key,count in policy['counts'].items():weights.append(dict(scene=key,examples=count,original_pct=100*count/n,weighted_objective_pct=100/3,weight=policy['weights'][key]))
 for key in sorted({r['scene'] for r in scene}):
  a=[r for r in scene if r['scene']==key];b=[r for r in original_scenes if r['scene']==key and r['bucket']=='all'];scenes.append(dict(scene=key,phase=a[0]['phase'],Original_MLP=statistics.mean(float(r['RMSE']) for r in b if r['method'].startswith('MLP')),Balanced_MLP=statistics.mean(float(r['RMSE']) for r in a if r['method'].startswith('MLP')),KF=float(next(r for r in a if r['method']=='KF')['RMSE']),CV5=float(next(r for r in a if r['method']=='CV5')['RMSE'])))
 for subset in ['ALL','gap1','gap2','gap4','gap8']:
  row={'subset':subset}
  for label,rows in [('Original',old),('Balanced',new)]:row[label+'_RMSE']=statistics.mean(float(r['endpoint_RMSE']) for r in rows if r['subset']==subset and r['predictor'].startswith('MLP'))
  fits.append(row)
 # Cross-study comparison only after asserting identical frozen detector/caches and windows.
 original_plan=json.loads((BASE/'plan.json').read_text());all_studies=[]
 for folder,label in [('five_position_mlp_v24','Original direct blend'),('horizon_velocity_mlp_v26','Velocity blend'),('gap_weighted_mlp_v27','Gap-weighted velocity blend'),('scene_balanced_mlp_v28','Scene-balanced direct blend')]:
  root=HERE.parent/folder/'results';plan=json.loads((root/'plan.json').read_text())
  for key in ['frozen_detector','source_caches','validation_windows','evaluation_windows']:assert plan[key]==original_plan[key]
  row={'technique':label}
  for phase in ['validation','evaluation']:
   r=next(r for r in read(root/f'{phase}_means.csv') if r['predictor']=='BLEND')
   for key in ['IDF1','HOTA']:row[phase+'_'+key]=float(r[key])
  all_studies.append(row)
 control={'technique':'KF only'}
 for phase in ['validation','evaluation']:
  r=next(r for r in read(BASE/f'{phase}_means.csv') if r['predictor']=='KF')
  for key in ['IDF1','HOTA']:control[phase+'_'+key]=float(r[key])
 all_studies.insert(0,control)
 plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11});fig,axes=plt.subplots(1,2,figsize=(12,4.8))
 for col,dx,label,color in [('original_pct',-.18,'Original sample share','#8e9fb1'),('weighted_objective_pct',.18,'Balanced objective share','#159599')]:
  bars=axes[0].bar([i+dx for i in range(3)],[r[col] for r in weights],width=.35,label=label,color=color);axes[0].bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
 axes[0].set_xticks(range(3),['04','05','11']);axes[0].set_ylim(0,100);axes[0].set_ylabel('Share (%)');axes[0].set_xlabel('Training scene');axes[0].set_title('Only training loss is scene-balanced');axes[0].legend(fontsize=9)
 for key,dx,label,color in [('Original_MLP',-.25,'Original direct MLP','#c6607c'),('Balanced_MLP',0,'Scene-balanced MLP','#13989a'),('KF',.25,'KF','#8498ad')]:axes[1].bar([i+dx for i in range(5)],[r[key] for r in scenes],width=.24,label=label,color=color)
 axes[1].set_xticks(range(5),[r['scene'][6:8] for r in scenes]);axes[1].set_xlabel('04/05/11=train;09/13=validation');axes[1].set_ylabel('Normalized endpoint RMSE');axes[1].set_title('Scene13 generalization remains difficult');axes[1].legend(fontsize=8);fig.suptitle('Same detector, same direct MLP, same validation criterion | neural means over3seeds');fig.tight_layout();fig.savefig(OUT/'scene_results.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.8))
 for ax,phase in zip(axes,['validation','evaluation']):
  rr=[r for r in tracking if r['phase']==phase];items=[next(r for r in rr if r['predictor']=='KF')]+[next(r for r in rr if r['predictor']==k and r['model']==m) for k,m in [('MLP','Uniform'),('MLP','SceneBalanced'),('BLEND','Uniform'),('BLEND','SceneBalanced')]]
  for key,dx,color in [('IDF1',-.18,'#149499'),('HOTA',.18,'#d6a04b')]:
   bars=ax.bar([i+dx for i in range(5)],[float(r[key]) for r in items],width=.35,label=key,color=color);ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
  ax.set_xticks(range(5),['KF','Original MLP','Balanced MLP','Original blend','Balanced blend'],rotation=18,ha='right');ax.set_ylim(0,67 if phase=='validation' else 53);ax.legend(loc='upper center',ncol=2);ax.set_title(phase+' | neural mean of3seeds')
 fig.tight_layout();fig.savefig(OUT/'tracking_results.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.2))
 for seed,color in zip([20261201,20261202,20261203],['#159599','#d29b47','#9869a8']):
  e=read(OUT/'models'/f's{seed}'/'epochs.csv');x=[int(r['epoch']) for r in e];axes[0].plot(x[1:],[float(r['train_loss']) for r in e[1:]],color=color,label=f'Seed{str(seed)[-2:]}');axes[1].plot(x,[float(r['loss']) for r in e],color=color);best=int(next(r for r in training if r['model']=='SceneBalanced' and int(r['seed'])==seed)['best_epoch']);chosen=next(r for r in e if int(r['epoch'])==best);axes[1].scatter([best],[float(chosen['loss'])],marker='*',s=100,color=color)
 axes[0].set_title('Training: weighted per-sample mean');axes[1].set_title('Validation: original unweighted SmoothL1');axes[0].legend()
 for ax in axes:ax.set_xlabel('Epoch');ax.set_ylabel('Displacement loss')
 fig.tight_layout();fig.savefig(OUT/'learning_curves.png',dpi=150);plt.close(fig)
 summary=dict(scene_weights=weights,scene_regression=scenes,validation_gap_errors=fits,cross_study=all_studies,consistent_improvement=False,baseline_replaced=False,all3models_trained=True,selected_epochs=[int(r['best_epoch']) for r in training if r['model']=='SceneBalanced'])
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Scene-balanced motion MLP experiment</title><style>body{margin:0;background:#edf3f4;color:#19343c;font:17px/1.9 system-ui,"Myanmar Sangam MN","Myanmar Text",sans-serif}main{max-width:1100px;margin:auto;padding:32px 22px}section{background:white;border-radius:18px;padding:25px;margin:22px 0}h1,h2{line-height:1.6}h2{color:#087b7e}img,video{width:100%;border-radius:12px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dbe5e7;text-align:left}th{background:#e8f4f3}pre{font-size:14px;white-space:pre-wrap;background:#edf4f5;padding:16px}a{color:#007b85}.call{border-left:5px solid #df9b3e;padding:12px 18px;background:#fff6e9}</style><main><h1>Scene၃ခုလုံးကို အလေးချိန်တူပေးပြီး trainလုပ်ခြင်း</h1><p>၂၀၂၆ ဒီဇင်ဘာ ၅ · V28 · Scene-balanced training loss, original direct-displacement MLP</p><section><h2>ရလဒ်</h2><p class="call"><b>ဒီနည်းကလည်း consistent tracking improvement မပေးပါ။</b> Validation position RMSEက0.6302 → 0.6296ဖြစ်ပြီး အလွန်နီးစပ်ပါတယ်။ KF+MLP blendမှာ FNလျော့ပေမယ့် IDF1/HOTAမတိုးပါ။ Evaluationမှာလည်း baselineကို အစားထိုးဖို့ အထောက်အထားမလုံလောက်ပါ။</p><p>Modelအသစ်3ခုကို backpropagationနဲ့ တကယ် trainထားပါတယ်။ <b>Controlက V24 original direct-displacement MLP</b> ဖြစ်ပါတယ်။ Failed velocity factorizationနဲ့ gap weightingကို မပေါင်းပါ။ Scene04အများဆုံးဖြစ်တဲ့ training imbalanceကို သီးခြားစစ်ခြင်းပါ။</p></section>'''
 h+='<section><h2>၁။ ဘာကြောင့် ဒီနည်းကို စမ်းသလဲ?</h2><p>Training examples67,527ခုထဲ scene04က49,888ခု(73.9%) ပါဝင်ပါတယ်။ ဒါကြောင့် modelက scene04ကိုပို fitလုပ်နေသလားဆိုတဲ့ hypothesisကို စမ်းပါတယ်။ Sceneတစ်ခုစီရဲ့ <b>total training-loss contribution</b>ကို တူအောင် inverse-frequency weightsပေးပါတယ်။ Datasetကိုလျှော့တာ၊ copyလုပ်တာ၊ sampling orderပြောင်းတာ မဟုတ်ပါ။</p>'+table(weights,['scene','examples','original_pct','weight','weighted_objective_pct'])+'<img src="scene_results.png" alt="Scene balancing and scene-level error"></section>'
 h+='''<section><h2>၂။ Equationနှင့် code</h2><pre>N = 67,527; S = 3; n_s = scene s ရဲ့ training-exampleအရေအတွက်
w_s = N / (S × n_s)

per_i = mean_xy SmoothL1(MLP(x_i), target_displacement_i)
training batch loss = mean_i(w_scene(i) × per_i)

Full-data objective = (mean_loss_scene04 + mean_loss_scene05 + mean_loss_scene11) / 3
Validation loss = original UNWEIGHTED SmoothL1 (မပြောင်းပါ)

Model unchanged:
Input16 → Linear32 → ReLU → Linear32 → ReLU → Linear2
Normalized displacement = MLP(standardized_input_clipped_to[-10,10])
Centre = last_observed_centre + last_WH × displacement</pre><p>Datasetတစ်ခုလုံးမှာ mean sample weight1ဖြစ်လို့ batch lossကို batch-sizeနဲ့စားပါတယ်။ Batchတစ်ခုချင်းမှာ scene3ခုအရေအတွက်တူဖို့မလိုပါ။ Uniform shuffled minibatchesရဲ့ expected objectiveက per-scene mean3ခုကို ပျမ်းမျှယူတာနဲ့တူပါတယ်။ Gradientတစ်ခုချင်းမှာ w_s/batch_size factorပါပြီး AdamWက parametersကို updateလုပ်ပါတယ်။</p><p>Architecture1,666parameters၊ same initialweights/common epochorders၊ same rawexamples/GT targets၊ original scaler၊ AdamW LR0.001/weightdecay0.0001၊ batch256၊ gradientclip5၊ max80၊ patience12၊ min_delta1e-6၊ original unweighted validation criterion၊ same frozen detectorနဲ့ fixed0.5blendကို ထိန်းထားပါတယ်။</p><p>Train scenes04/05/11 first halves၊ validation09/13၊ evaluation02/10 selected windowsပါ။ Featuresက last5actual observed detection centresနဲ့timestamps/query horizonဖြစ်ပြီး KF/GT/imagefeaturesကို MLPinputမပေးပါ။ GTက offline owner filteringနဲ့ loss targetအတွက်ပါ။ YOLOမtrainပါ။ Runtimeမှာ confirmed history5ခုနဲ့elapsed1..8ရှိမှ MLPcentreသုံးပြီးကျန်နေရာမှာ KFfallbackပါ။ KFboxsize/covarianceနဲ့ ownHungarian/lifecycleဆက်ရှိပါတယ်။</p></section>'''
 h+='<section><h2>၃။ Learningအထောက်အထား</h2><img src="learning_curves.png" alt="Training and validation curves">'+table(training,['model','seed','best_epoch','epochs_run','validation_loss','validation_RMSE','linear1_gradient','linear2_gradient','linear3_gradient'])+'''<p>Scene-balanced checkpointsကepochs5/3/5မှာ ရွေးထားပါတယ်။ Three layersလုံး gradientရှိပြီး selected weightsပြောင်းကြောင်း စစ်ထားပါတယ်။ ဒီexperimentရဲ့ validation_loss columnနှစ်မျိုးလုံးက တူညီသော unweighted objectiveဖြစ်လို့ ယှဉ်နိုင်ပါတယ်။ Seed3ခုရဲ့ ရလဒ်ကို ပျမ်းမျှနှင့်SDဖြင့် reportပြီး bestseedမရွေးပါ။</p></section>'''
 h+='<section><h2>၄။ Prediction error ဘယ် scene/gapမှာ ပြောင်းသလဲ?</h2>'+table(scenes,['phase','scene','KF','CV5','Original_MLP','Balanced_MLP'])+table(fits,['subset','Original_RMSE','Balanced_RMSE'])+'''<p>Neural columnsက seed3ခုRMSEရဲ့ပျမ်းမျှပါ။ Errorကိုlast observed width/heightနဲ့normalizeလုပ်ထားပြီးpixelsမဟုတ်ပါ။ Aggregate errorအလွန်နီးစပ်တာကို practical improvementဟုမခေါ်ပါ။ Scene13မှာerrorကြီးတာ ဆက်ရှိနေပါတယ်။ Horizon targetsတွေက simulated missing-observation intervalsဖြစ်ပြီး natural occlusion episodesမဟုတ်ပါ။</p><p>Training lossကိုသာbalanceလုပ်ပါတယ်။ Training scalerကoriginal example-weighted scalerအတိုင်းဖြစ်ပြီး feature-domain imbalanceကို သီးခြားမပြောင်းပါ။ ဒါကြောင့် data imbalanceမရှိကြောင်း သို့မဟုတ် generalizationပြဿနာအားလုံးကို စမ်းပြီးကြောင်း မဆိုလိုပါ။</p></section>'''
 h+='<section><h2>၅။ Tracking results</h2><img src="tracking_results.png" alt="Tracking comparisons">'
 for phase in ['validation','evaluation']:h+='<h3>'+phase+'</h3>'+table([r for r in tracking if r['phase']==phase],['model','predictor','models','IDF1','HOTA','FP','FN','IDSW','Frag'])
 h+='''<p>Blendကိုယှဉ်ရင် validation FN2675 → 2660.7လျော့ပေမယ့် IDF1 53.387 → 53.276၊ HOTA42.783 → 42.134 ဖြစ်ပါတယ်။ Evaluation FN10423.3 → 10408လျော့ပေမယ့် IDF1 39.363 → 39.220၊ HOTA33.424 → 33.263 ဖြစ်ပါတယ်။ FNတစ်ခုတည်းကိုကြည့်ပြီး modelပိုကောင်းတယ်လို့မဆိုပါ။</p><p>Decimal countsကseed3ခုရဲ့ပျမ်းမျှဖြစ်ပြီး fractional eventsမဟုတ်ပါ။ Deterministic KF/Linear5ကို neural seeds3ခုအဖြစ်မတွက်ပါ။ Small differencesတွေအတွက် confidence interval/significanceမကြေညာပါ။</p></section>'''
 h+='<section><h2>၆။ အခုအထိ motion experimentတွေကို တစ်နေရာတည်းကြည့်ရန်</h2>'+table(all_studies,['technique','validation_IDF1','validation_HOTA','evaluation_IDF1','evaluation_HOTA'])+'''<p>ဒီဇယားထဲ detector checkpoint၊ cached detectionsနဲ့ validation/evaluation windowsတူကြောင်း codeနဲ့ assertစစ်ထားပါတယ်။ Branchတွေကိုပေါင်းထားတာမဟုတ်ပါ။ Scene-balanced modelကoriginal direct MLPကိုပြင်ထားပြီး gap-weighted modelကvelocity branchကိုပြင်ထားတာပါ။ Sceneတွေကိုအရင်ကကြည့်ဖူးပြီးသားဖြစ်လို့ independent testအသစ်မဟုတ်ပါ။</p><p><b>Position-only learningပြောင်းလဲမှုတွေက ရလဒ်ကိုပြောင်းစေပေမယ့် ID continuityတည်ငြိမ်စွာတိုးကြောင်း မပြနိုင်သေးပါ။</b> ဒါက neural networksအားလုံးမကောင်းဟုဆိုလိုတာမဟုတ်ပါ။ Matching competitionနဲ့ identity ambiguityကို position lossတစ်ခုတည်းက အာမခံမဖြေရှင်းနိုင်ကြောင်း အရင်failure auditနဲ့ တွဲရှင်းပြနိုင်ပါတယ်။</p></section>'''
 h+='''<section><h2>၇။ Before/After video</h2><video controls preload="metadata" poster="before_after_poster.png"><source src="before_after90.mp4" type="video/mp4"></video><p>Leftကoriginal direct MLP၊ rightကscene-balanced direct MLPပါ။ TopကMLPcentre၊ bottomကfixed0.5blendပါ။ Same firstseed၊ sourceframes264..353၊ playback10FPS/source30FPSပါ။ PanelIDsကlocalဖြစ်ပြီး qualitative illustrationသာဖြစ်ပါတယ်။ GTမသုံးပါ။</p><p><a href="blend30.mp4">Fresh image inference standalone30frame demo</a> ကိုလည်းrunပြီး cached tracking outputနဲ့အတိအကျတူကြောင်းစစ်ထားပါတယ်။</p></section>'''
 ko='''교수님, 이번에는 학습 장면의 불균형을 따로 확인했습니다. 전체 학습 예제의 약74퍼센트가04번 장면에서 나왔기 때문에, 세 장면의 loss 기여도가 같아지도록 가중치를 주었습니다. 기존 direct-displacement MLP를 사용했고, gap 가중치나 속도 출력 방식은 함께 적용하지 않았습니다. 검증 기준도 기존의 가중치 없는 loss로 유지했습니다. 세 개의 seed로 학습한 결과, 검증 위치 오차는0.6302에서0.6296으로 거의 같았습니다. Blend에서는 FN이 조금 줄었지만, 검증과 평가의 IDF1과 HOTA는 높아지지 않았습니다. 따라서 이 방식으로 기존 모델을 대체하지 않고, 장면 불균형만 조정하는 것으로는 충분하지 않았다는 비교 실험으로 정리했습니다.'''
 my='''ဒီတစ်ခါtraining sceneမညီမျှမှုကိုသီးခြားစမ်းပါတယ်။ Trainingexamplesရဲ့74%ခန့်ကscene04ကဖြစ်လို့scene3ခုရဲ့losscontributionကိုတူအောင်weightပေးပါတယ်။ OriginaldirectMLPကိုသုံးပြီးgapweightingနဲ့velocityoutputကိုမပေါင်းပါ။ Validationcriterionလည်းမူလunweightedlossအတိုင်းထားပါတယ်။ Seed3မျိုးနဲ့trainပြီးvalidationerror0.6302ကနေ0.6296ဖြစ်လို့အလွန်နီးစပ်ပါတယ်။ BlendမှာFNနည်းနည်းလျော့ပေမယ့်validation/evaluationIDF1နဲ့HOTAမတိုးပါ။ ဒါကြောင့်baselineကိုမအစားထိုးဘဲsceneimbalanceတစ်ခုတည်းပြင်တာမလုံလောက်ကြောင်းcomparisonအဖြစ်reportလုပ်ပါမယ်။'''
 (OUT/'script_ko.txt').write_text(ko);(OUT/'script_my.txt').write_text(my);h+='<section><h2>Professorကို ရှင်းပြရန်</h2><p><b>Korean</b><br>'+ko+'</p><p><b>မြန်မာ</b><br>'+my+'</p></section>'
 h+='''<section><h2>Verificationနှင့် files</h2><p>Datasets/scaler hashes၊ initialweights/common shuffleorders၊ macro-scene lossနဲ့ weighted-sample meanတူခြင်း၊ manual gradient၊ nonzero layer gradientsနဲ့ selected weight updatesကိုစစ်ထားပါတယ်။ Model hashesကိုtrackingမတိုင်မီfreezeပြီး validation summaryကိုevaluationမတိုင်မီlockလုပ်ပါတယ်။ Native TrackEvalနဲ့independent identity-count oracle၊ independent NumPy2 regression/scenecount/weight/objective verificationပါရှိပါတယ်။ KF/Linear5 outputsတွေကoldarchiveနဲ့byte-for-byteတူပြီးnewexportboxesအားလုံးကsamefro zendetector outputsကဖြစ်ကြောင်းစစ်ပါတယ်။</p><p>Examplesတွေကထပ်နေသောhistory/horizonများပါဝင်လို့independentpeopleအရေအတွက်မဟုတ်ပါ။ Validation/evaluation selectedwindowsစုစုပေါင်း1,261framesဖြစ်ပြီးMOT17/MOT20တစ်ခုလုံးကိုဒီexperimentမှာမrunပါ။ Resultsကpreviously inspected developmentscenesအတွက်သာဖြစ်ပြီး pristine held-out generalizationမဟုတ်ပါ။ Detectorအသစ်၊ appearance/identity/no-match headအသစ်မtrainပါ။</p><ul><li><a href="scene_weights.json">Frozen scene weights</a> · <a href="plan.json">Experiment plan</a></li><li><a href="scene_regression.csv">Scene errors</a> · <a href="prediction_metrics.csv">Gap errors</a> · <a href="tracking_comparison.csv">Tracking means + SD</a></li><li><a href="training_comparison.csv">Training details</a> · <a href="matched_tests.json">Matched/gradient tests</a></li><li><a href="verification.json">Verification</a> · <a href="numeric_checks.json">Independent numeric checks</a></li><li><a href="../train_scene.py">Training code</a> · <a href="../settings_scene.py">Weight construction</a> · <a href="../README.md">Reproduce</a></li><li><a href="models/s20261201/best.pt">Fixed firstseed checkpoint (not bestseed selected)</a></li><li><a href="../../five_position_mlp_v24/results/report_my.html">Original direct MLP report</a></li></ul></section></main></html>'''
 h=h.replace('samefro zendetector','same frozen detector');(OUT/'report_my.html').write_text(h)
 print('SCENE-BALANCED REPORT COMPLETE',fits[0],summary['selected_epochs'])
if __name__=='__main__':main()
