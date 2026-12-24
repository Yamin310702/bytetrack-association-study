"""Three-page report: actual training, primary comparison and full-TRAIN supplement."""
import common139 as c
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=c.verify();A=json.loads((c.OUT/'train_comparison.json').read_text());B=json.loads((c.OUT/'full_train_comparison.json').read_text());U=json.loads((c.OUT/'training_unique_coverage.json').read_text());T=json.loads((c.OUT/'training_complete.json').read_text());assert T['models_actually_trained']==9
 prefix={r['variant']:r for r in A['combined']};full={r['variant']:r for r in B['combined']};history=list(csv.DictReader(open(c.OUT/'training_history.csv')));op=list(csv.DictReader(open(c.OUT/'full_train_override_opportunities.csv')));permit=next(r for r in op if r['permitted']=='True');root=next(r for r in op if r['seed']=='20261202' and r['scene']=='MOT17-05-FRCNN' and r['frame']=='283')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 fig,ax=plt.subplots(figsize=(9.6,2.5))
 for s,col in zip(p['seeds'],['#087e8b','#a377b1','#d49b37']):
  vals=[np.mean([float(r['loss']) for r in history if int(r['seed'])==s and int(r['update'])==ep]) for ep in range(1,201)];ax.plot(range(1,201),vals,label=f'Seed {s-20261200}',color=col)
 ax.set_title('Real backpropagation: training objective, mean of 3 fitting folds',fontsize=11,fontweight='bold');ax.set_xlabel('Fixed optimizer updates');ax.set_ylabel('Training loss');ax.legend(frameon=False,ncol=3);fig.tight_layout();fig.savefig(c.H/'training_loss.png');plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(9.6,2.7));x=np.arange(3)
 for ax,key,title in [(axes[0],'IDSW','Full TRAIN sequences: ID switches'),(axes[1],'HOTA','Full TRAIN sequences: HOTA')]:
  for i,(mode,label,color) in enumerate([('V129','V129','#4e6a80'),('V138','V138 guard','#b48abe'),('selective_override','V139 selective','#087e8b')]):
   v=[float(full[f'{mode}_s{s}'][key]) for s in p['seeds']];ax.bar(x+(i-1)*.23,v,.22,color=color,label=label)
  ax.set_xticks(x,['Seed1','Seed2','Seed3']);ax.set_title(title,fontweight='bold',fontsize=11);ax.set_ylabel(key);ax.set_ylim(0,145 if key=='IDSW' else 60)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False);fig.tight_layout(rect=[0,.13,1,1]);fig.savefig(c.H/'full_results.png');plt.close(fig)
 def table(head,rows):return '<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
 def img(name):return '<img src="'+(c.H/name).as_uri()+'">'
 def page(n,title,sub,parts):return '<section><div class="eyebrow">V139 / TRAINED SELECTIVE GUARD OVERRIDE</div><h1>'+title+'</h1><p class="sub">'+sub+'</p>'+''.join(parts)+f'<footer>Training data only | Frozen operating point | No independent-test claim <b>{n} / 3</b></footer></section>'
 def metric_rows(idx):
  rows=[]
  for mode,label in [('V129','V129'),('V138','V138 guard'),('selective_override','V139 trained override')]:
   r=[idx[f'{mode}_s{s}'] for s in p['seeds']];rows.append([label,' / '.join(x['IDSW'] for x in r),' / '.join(f'{float(x["IDF1"]):.3f}' for x in r),' / '.join(f'{float(x["HOTA"]):.3f}' for x in r)])
  return rows
 pages=[]
 pages.append(page(1,'The selective override was trained; the IDSW goal is not met','9 heads =3 seeds ×3 whole-video folds, each fixed200 updates. All previous models remain frozen.',[
 '<div class="callout mm"><b>Safe override ကို သင်တဲ့ MLP အသစ်ကို တကယ် train လုပ်ပြီး စစ်ထားပါတယ်။</b> FN/IDF1 ကို မဆိုးစေပါ။ သို့သော် V138 ထက် ID switches ထပ်လျော့လာတာ မရှိသေးပါ။ Full-sequence စစ်ဆေးမှုမှာ HOTA အနည်းငယ်တက်တာကိုသာ တွေ့ပါတယ်။</div>',
 '<div class="flow"><b>Existing context64 +8 current candidate/competition score features</b><br>→ 72 inputs →16 ReLU →1 safe-override logit<br><b>1,185 trainable parameters</b>; V129 continuity, person head, detector, appearance extractor and no-match stay frozen.</div>',
 '<p><b>Runtime rule:</b> only an otherwise eligible candidate with <code>A_V129 <=0 &lt; A_fused</code> can request override. Restore its original fused score only when the new head’s sigmoid score is <b>>=0.90</b>; otherwise keep V138’s guard. Alias/collision rules still apply. This is a fixed operating point, not calibrated 90% safety.</p>',
 table(['TRAIN evidence','Per fitting fold','Unique events across folds/seeds'],[['Verified safe prior re-links','31-36 safe queries','41 candidate events'],['Known unsafe / hard negatives','338-459 unsafe edges;105-143 hard','525 known unsafe candidate events'],['V138-vetoed, fused-positive safe examples','Only0-1 per fold','4 verified safe events'],['V138-vetoed, fused-positive unsafe examples','0-2 per fold','10 known unsafe events']]),
 '<p><b>Labels:</b> positives require verified correct prior ID and no known mixed last-12 source history. Known wrong-person, source-conflict and wrong-prior actions are unsafe. Unknowns remain masked. Physical same-person labels or synthetic identity probes are not substituted for safe prior-ID actions.</p>',
 img('training_loss.png'),
 '<p class="small">Whole held04/05/11 excluded from each head’s full other-nine-video fitting, normalization and V138 decoder rollout. Current/past features only. Features were locked before label join. AdamW lr.001, decay.0001, gradient clip5; query/class-balanced BCE, hard-negative weight3, conditional blocked-domain BCE and same-query ranking. Final update200 and threshold.90 were fixed before training; no held metric/checkpoint selection or threshold sweep. Counts describe repeated candidate events, not independent people/episodes.</p>'
 ]))
 pages.append(page(2,'Primary comparison: same FN, IDSW and IDF1 as V138','Original974 TRAIN-prefix frames:04=367,05=292,11=315. Seed order is1 /2 /3.',[
 table(['Model','IDSW ↓','IDF1 ↑','HOTA ↑'],metric_rows(prefix)),
 '<div class="cards"><div><strong>0</strong>override permissions<br>on original prefixes</div><div><strong>9 / 9</strong>output arrays exactly<br>equal to V138</div><div><strong>7,822</strong>FN per combined result<br>unchanged across methods</div></div>',
 '<p>The prefix replay exposes only <b>two effective override opportunities</b>: one in seed1 and one in seed2; both have conservatively unknown action labels. The new head rejects them with scores <b>0.705163</b> and <b>0.825304</b>. There are no verified safe override opportunities in these prefixes; unknown does not mean wrong-person.</p>',
 '<h2>The previously harmful frame283 override stays rejected</h2>',
 table(['Seed2 / Scene05 / new64 → source57','Value'],[['V129 advantage','-0.064810'],['Frozen-person advantage','+0.036920'],['New safe-override score','0.825304 < fixed0.90'],['V139 advantage after guard','-0.064810: remains no-match']]),
 '<p><b>Correct frame62 recovery is retained in all3 seeds.</b> Source6 already has positive V129 advantage, so it does not require an override. Actual accepted advantages remain <b>+0.285257 /+0.659632 /+0.510126</b>. Full sequence replay reproduces every original selective prefix exactly.</p>',
 '<div class="callout mm">မူလ comparison မှာ head အသစ်က guard ကို မဖွင့်ပါ။ ဒါကြောင့် V138 ရဲ့ safe behavior ကို ထိန်းနိုင်ပေမယ့် ID switch လျော့တဲ့ အကျိုးအသစ် မရပါ။ Frame-62 ကို ထိန်းနိုင်ခြင်းက V138 မှာ ရပြီးသားအကျိုးဖြစ်ပါတယ်။</div>',
 '<p><b>Selection:</b> the predeclared goal requires every scene +combined, all seeds, no higher FN/IDSW or lower IDF1 against both V129/V138, plus strictly lower primary-seed combined IDSW and frame62 retention. Non-inferiority and retention pass; strict IDSW improvement fails. No new model is selected. Primary seed is20261203 (seed3).</p>',
 '<p class="small">Initial head output is0.5, below threshold, and reproduces V138 exactly. All36 reference/closed-control scene-seed arrays and48 metric rows match archives;45 independent native IDTP checks. No IDF1/HOTA frame-chunk averaging. Complete per-scene/all-seed results are retained, including the unguarded V137 reference.</p>'
 ]))
 full_delta=float(full['selective_override_s20261202']['HOTA'])-float(full['V138_s20261202']['HOTA'])
 pages.append(page(3,'Full TRAIN supplement: a small HOTA gain, no added IDSW gain','Same fixed heads/settings, tested once over1050+837+900=2,787 frames. This is repeated development data.',[
 img('full_results.png'),
 table(['Model; seed1 /2 /3','IDSW ↓','IDF1 ↑','HOTA ↑'],metric_rows(full)),
 f'<p><b>Against V138, seed2:</b> IDSW remains <b>131</b>; IDF1 remains <b>65.492565</b>; FN remains <b>24,519</b>. HOTA rises <b>52.408398 →52.459262</b> (<b>+{full_delta:.6f}</b> points). Other seeds are unchanged. There are no FN/IDSW/IDF1 regressions in any scene/seed against either V129 or V138.</p>',
 '<p><b>Keep attribution clear:</b> V129 seed2 has133 switches; V138 already reduces this to131. V139 also has131. That two-switch gain belongs to the existing guard, not the newly trained head.</p>',
 table(['Only permitted new re-link','Observed value'],[['Scene04, seed2, frame788','new153 → source71'],['Head score / prior / fused advantage','0.924491 /-0.023992 /+0.125242'],['Conservative action supervision','Unknown (-1); not relabeled as verified safe'],['Global IDTP vs V138','35,235 →35,235: unchanged']]),
 '<p>Full replay exposes only <b>7 effective opportunities</b>; all have conservative unknown action labels. One is permitted. A small HOTA increase does not verify that individual re-link or demonstrate fewer switches. Its event-level safety/precision cannot be estimated from these masked labels.</p>',
 '<div class="callout mm">ပို train လုပ်ရုံထက် V138 ပယ်ထားတဲ့ တကယ့် override အခြေအနေထဲက GT ဖြင့် အတည်ပြုနိုင်တဲ့ safe examples နဲ့ hard negatives ပိုလိုပါတယ်။ လက်ရှိရလဒ်မှာ V138 ကို reference အဖြစ် ဆက်ထားပြီး HOTA အနည်းငယ်တက်တာကို secondary finding အဖြစ်သာ တင်ပြသင့်ပါတယ်။</div>',
 '<p class="small">Supplement was registered after the training-support audit, before any selective runtime results, with the already fixed heads; it is not used for model promotion. No thresholds/checkpoints were changed. TRAIN only: MOT17 seven registered scenes and Dance0001/0002/0006; no0016/0020 or other protected/comparison access.87 original hashes unchanged;9 trained heads/1,800 updates;90 total native IDTP checks. Supplementary full-prefix consistency9/9; closed-control full metric rows12/12. Source labels and all previous weights remain unchanged. A JSON-only serialization repair resumed the already saved first checkpoint without retraining it.</p>'
 ]))
 css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#1a3947;font-family:Arial,"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:12px;line-height:1.5}section{width:210mm;height:297mm;background:white;padding:12mm 13mm 16mm;position:relative;page-break-after:always;overflow:hidden}section:last-child{page-break-after:auto}.eyebrow{font-size:9px;color:#087e8b;letter-spacing:1.2px;font-weight:bold}h1{font-size:25px;line-height:1.15;margin:9px 0;letter-spacing:-.5px}h2{font-size:14px;color:#087e8b;margin:14px 0 5px}.sub{font-size:11px;color:#66808d;margin:0 0 13px}.callout{background:#edf7f5;border-left:4px solid #087e8b;border-radius:5px;padding:10px 12px;margin:12px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",Arial,sans-serif;font-size:11.7px;line-height:1.8}.flow{padding:12px;border:1px solid #bcd4df;border-radius:7px;text-align:center;background:#f4f8fa;line-height:1.8;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:10.5px;margin:12px 0}th{background:#1c4253;color:white;text-align:left;font-size:9.5px;padding:9px 7px}td{padding:9px 7px;border-bottom:1px solid #dbe7eb;vertical-align:top}tr:nth-child(even){background:#f6f9fa}p{margin:10px 0}.small{font-size:9.1px;line-height:1.45;color:#607986}img{width:100%;display:block;margin:10px 0}.cards{display:flex;gap:10px;margin:15px 0}.cards>div{flex:1;padding:12px;border:1px solid #d8e5ea;border-radius:6px;font-size:10px;color:#617b88}.cards strong{font-size:27px;color:#087e8b;display:block}code{font-size:11px}footer{position:absolute;bottom:8mm;left:13mm;right:13mm;font-size:8px;border-top:1px solid #dbe7eb;color:#6c838e;padding-top:7px}footer b{float:right}@media print{body{background:white}}'''
 out=c.ROOT.parent.parent/'output/pdf/V139_Trained_Selective_Override_Comparison.html';out.write_text('<!doctype html><meta charset="utf-8"><title>V139 Trained Selective Override</title><style>'+css+'</style>'+''.join(pages))
 md='''# V139: trained selective override for V138

Completed real backprop training and locked comparisons. Goal of fewer IDSW than V138 NOT met. V138/V129 reference retained; no rethreshold/refit/deployment.

- 9 heads (3seeds x3whole-video folds),1185parameters,72->16ReLU->1, fixed200updates each (1800history rows),AdamW.001/wd.0001/clip5. All old models frozen. Only existing structurally/alias-eligible A0<=0<Af candidates can override; sigmoid>=.90 restores original fused score; otherwise V138guard remains. Threshold fixed before training; scores not calibrated safety probabilities.
- GT-free full other-nine-video V138 rollouts generated/locked before label join. Current context64 +8 current score/competition features. New extra normalization fitother9 only; original64 norm frozen. Query/class balanced BCE, hardnegative3, blocked-domain BCE and samequeryranking. Unknown never negative; no synthetic physical identity positives used as safe-prior labels.
- Perfold31-36safequeries,338-459knownunsafeedges,105-143hardnegatives. Unique acrossfits41safe/525unsafe candidateevents. Actual V138vetoed/fusedpositive training scope only0-1safe perfit,4unique safeevents/10uniqueunsafeevents. Counts repeated acrossfolds/seeds are not independent people or episodes.
- Primary974TRAINprefixframes: selectivepermissions0; all9 outputs equalV138. CombinedIDS31/32/31 andIDF173.562970/72.930298/72.416590 equalbothV129/V138. FN7822 percombined row unchanged. Harmfulf283seed2override score.825304 rejected byfixed.90; frame62recoveryall3retained at+.285257/+.659632/+.510126. Only2effectiveprefixopportunities,bothconservativeunknown.
- FullTRAINsupplement (registered after fit-support census, BEFORE any selective runtime results): same frozenheads once on complete04/05/11 (1050+837+900=2787frames), no promotion/tuning. NativefullGTcopied fromonlyregisteredTRAINsources. V129IDS128/133/132; V138128/131/132; selective128/131/132. V138andselectiveIDF165.877323/65.492565/64.914498; FN24519 unchanged. Every scene/seed noninferiority vs bothV129/V138 passes, but no additional IDSWgain.
- One override, Scene04seed2f788new153->old71, score.924491, A0-.023992,Af+.125242; original conservative actionlabelunknown remainsunknown. Full7effectiveopportunities allunknown. Seed2HOTA52.408398->52.459262 (+.050864),IDTP35235unchanged. Cannot call this re-link GTverified safe or claim precision from maskedlabels.
- The fullseed2two-switch gain vsV129 is ALREADY present inV138; do not attribute it to the new head. Primary strict lowerregisteredseed3IDSW/allsceneallseedconstraints not met; no new best model selected.

Scope: registered TRAINMOT17 02/04/05/09/10/11/13 andDance0001/0002/0006. Entireheld04/05/11 excluded perhead; repeateddevelopment, not independentwholepipelinevalidation. NO0016/0020 or otherprotected/comparisondata. 87sourcehashesunchanged;36exactreference/closedprefixarrays;48exactprefixmetricrows;45primary+45fullnativeIDTPchecks;fullselectiveprefixconsistency9/9. Old labels/weights preserved.

Implementation repairs: NumPy scalar JSON metadata sanitized; first200-update savedhead reused, remaining8trained once. Supplementary output-path remapping restored original prefix referencepath after a replay-only failure; no source/model/settings/primaryresults altered.

Artifacts: results/label_summary.csv;training_unique_coverage.json;training_history.csv;models/;train_comparison.json;full_train_comparison.json;tracking/train/metrics.csv;tracking/full_train/metrics.csv;train_override_opportunities.csv;full_train_override_opportunities.csv;selection.json;integrity_checks.json. model139.py/adapter139.py implement head and runtime gate.
'''
 (c.H/'REPORT.md').write_text(md);print(out)
if __name__=='__main__':main()
