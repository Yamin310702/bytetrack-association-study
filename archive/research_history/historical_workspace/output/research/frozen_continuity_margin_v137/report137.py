"""Completed three-step experiment: full results and compact Burmese explanation."""
import common137 as c
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=c.verify();metrics=list(csv.DictReader(open(c.OUT/'tracking/final/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in metrics};K=json.loads((c.OUT/'key_cases.json').read_text());F=json.loads((c.OUT/'fit_protection_summary.json').read_text());E=json.loads((c.OUT/'protected_control_equivalence.json').read_text());assert E['all_byte_identical'];sel=json.loads((c.OUT/'selection.json').read_text());assert sel['selected'] is None
 names={'V129':'V129','V133_guard':'V133 guard','V133_mask':'V133 mask','V133_distill':'V133 distill','V135_control':'V135 control','V135_split':'V135 split','frozen_person':'V137 frozen continuity + person','continuity_refit':'V137 continuity refit control','margin_protected':'V137 margin protection'}
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 a=next(r for r in K if r['mode']=='frozen_person' and r['seed']==p['seeds'][0] and r['frame']==62);values=[a['V129_advantage']]+[next(r['final_advantage'] for r in K if r['mode']==m and r['seed']==p['seeds'][0] and r['frame']==62) for m in p['modes']];labels=['V129','Step1: frozen continuity\n+ trained person','Step3: continuity refit','Step3: margin protection'];fig,ax=plt.subplots(figsize=(9.6,2.6));ax.barh(range(4),values,color=['#33536b','#087e8b','#b689b5','#e2a748']);ax.axvline(0,color='#244454',lw=1);ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlim(-.10,.36);ax.set_xlabel('Matching advantage: positive is required');ax.set_title('Correct frame62 re-link, seed1: freezing restores it; refitting loses it',fontsize=11,fontweight='bold')
 for i,v in enumerate(values):ax.text(v+(.006 if v>=0 else -.006),i,f'{v:+.4f}',va='center',ha='left' if v>=0 else 'right')
 fig.tight_layout();fig.savefig(c.H/'f62_three_steps.png');plt.close(fig)
 def table(head,rows):return '<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
 def img(name):return '<img src="'+(c.H/name).as_uri()+'">'
 def page(n,title,sub,body):return '<section><div class="eyebrow">V137 / THREE-STEP TRAINING EXPERIMENT</div><h1>'+title+'</h1><p class="sub">'+sub+'</p>'+''.join(body)+f'<footer>TRAIN development only | Frozen settings and fixed checkpoints <b>{n} / 2</b></footer></section>'
 rows=[]
 for mode,label in names.items():
  r=[idx[f'{mode}_s{s}','COMBINED_SEQ'] for s in p['seeds']];rows.append([label,' / '.join(x['IDSW'] for x in r),' / '.join(f'{float(x["IDF1"]):.3f}' for x in r),' / '.join(f'{float(x["HOTA"]):.3f}' for x in r)])
 pages=[]
 pages.append(page(1,'All three steps completed; no new best model selected','27 trained checkpoints. Every setting and the final update60 checkpoint were fixed before Step1.',[
 '<div class="callout mm"><b>Continuity ကို freeze လုပ်တာက weight drift ကို တားနိုင်ခဲ့ပါတယ်။</b> ဒါပေမယ့် tracking ရလဒ်က seeds အားလုံးမှာ မကောင်းလာပါ။ Margin loss ထည့်တာက training margins ကို ကူညီပေမယ့် final matches ကို မပြောင်းနိုင်သေးပါ။</div>',
 table(['Step / version','Trainable','Frozen / comparison'],[['1. frozen_person','Person MLP only: 1,057 parameters','V129 continuity 2,226 parameters exact at every update'],['2. comparison','No training','Frozen-person vs no-head V129, all V133 and V135 references; native metrics completed before Step3'],['3a. continuity_refit','Continuity 2,226; 60 more updates','Step1 person weights frozen; matched control'],['3b. margin_protected','Same continuity; same60 updates','Same initialization/data/optimizer; only adds margin loss, weight1']]),
 '<p><b>Combined metrics, seed1 / seed2 / seed3:</b> same detections and original 974 prefix frames. Every combined row has FN <b>7,822</b>, FP <b>770</b>, Frag <b>123</b>.</p>',
 table(['Model','IDSW ↓','IDF1 ↑','HOTA ↑'],rows),
 '<p><b>Selection:</b> none passes every scene + combined, every seed, with FN/IDSW non-increasing and IDF1 non-decreasing against V129, V133 distill and V135 split, plus strictly lower primary-seed IDSW. Registered primary seed is <b>seed3 (20261203)</b>. Keep the existing reference; no extra epochs or settings were tried after these results.</p>',
 '<p class="small">Training:3 seeds ×3 whole-video folds ×3 versions =27 checkpoints. Step1 uses60 person-only updates; Step3 branches start from that same Step1 state and each use60 continuity-only updates. AdamW lr.001, weight decay.0001, clip5. Fixed V135 fusion: z_action=z_continuity-tanh(z_person), candidate=base-4sigmoid(z_action). Original no-match/bias/gates/decoder/YOLO/OSNet stay fixed. Identity and prior-continuity labels remain separate; original arrays are unchanged.</p>'
 ]))
 fitrows=[[f'Seed {r["seed"]-20261200}',f'{r["control_repeated_fit_margin_violations"]} -> {r["protected_repeated_fit_margin_violations"]}',f'{r["control_repeated_fit_zero_crossings"]} -> {r["protected_repeated_fit_zero_crossings"]}'] for r in F]
 pages.append(page(2,'What the freeze and margin tests established','The proposed protection is a soft training loss; it does not impose a runtime score floor.',[
 img('f62_three_steps.png'),
 '<div class="formula"><b>Additional loss in Step3b</b><br><code>L_keep = mean ReLU(A_V129 - A_new)</code><br>Only TRAIN candidates with strict verified correct-prior label1 and A_V129 &gt;0.<br>Unknown / wrong-prior / wrong-person negatives are not protected.</div>',
 table(['Fit diagnostics: control -> protected','Below teacher margin','Teacher-positive -> nonpositive'],fitrows),
 '<p class="small">Counts sum three fitting folds within each seed and repeat examples; they are not independent episodes or ID switches. A below-teacher margin can still be positive. Total repeated-edge shortfalls drop210 ->171, but one fitting-edge observation still crosses0 in seed2 in both arms. The loss is not a hard guarantee.</p>',
 '<p><b>Held Scene11, frame62, seed1:</b> V129 +0.138; frozen-person <b>+0.285</b> (correct link restored); continuity-refit <b>-0.035</b>; margin-protected <b>-0.027</b>. Margin protection moves the score in the intended direction but remains below0. Scene11 is excluded from that model’s fitting and teacher collection; frame62 was not inserted into training.</p>',
 '<p><b>Matched comparison:</b> margin-protected and refit-control predictions are <b>byte-identical in all9 scene/seed pairs</b>. Thus the added margin loss has no measured tracking gain in this fixed experiment. The wrong Scene05 frame254 new54 -> old29 link remains accepted in every new version and seed.</p>',
 '<p><b>Frozen-person seed2 limitation:</b> Scene05 adds unknown-label new64 -> old57 at frame283 and changes the frame286 source choice. Whole-prefix IDSW increases1 and combined IDF1 drops0.016222 vs V129. Those individual ambiguous pairs remain GT-unknown; they are not relabeled wrong-person solely from the metric regression.</p>',
 '<div class="callout mm">အဆင့် ၁ က frame-62 ပြဿနာကို ကယ်နိုင်ပေမယ့် seed 2 မှာ error အသစ်ရှိပါတယ်။ အဆင့် ၃ က margin ကို နည်းနည်းကောင်းစေပေမယ့် matching boundary ကို မကျော်နိုင်သေးပါ။ ဒါကြောင့် ဒီစမ်းသပ်ချက်ကို “တိုးတက်ပြီးသား solution” လို့ မတင်ပြသင့်ပါ။</div>',
 '<p class="small"><b>Scope / checks:</b> registered TRAIN MOT17 02/04/05/09/10/11/13 and Dance0001/0002/0006 only. Whole-held04/05/11 excluded per fold; evaluation prefixes367/292/315 are repeated development data, not independent validation. No Dance0016/0020 or other protected/comparison tuning.27 freeze/split checks;118 original hashes unchanged;156 copied reference metric rows exact;144 native IDTP checks. All predictions and checkpoints locked before metrics. Full per-scene/seed metrics, changed actions, scores, fit protection and selection rules are retained in results/.</p>'
 ]))
 css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#edf1f3;color:#193747;font-family:Arial,"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:12px;line-height:1.5}section{width:210mm;height:297mm;position:relative;background:white;padding:12mm 13mm 16mm;page-break-after:always;overflow:hidden}section:last-child{page-break-after:auto}.eyebrow{font-size:9px;letter-spacing:1.3px;color:#087e8b;font-weight:bold}h1{font-size:24px;line-height:1.15;margin:9px 0;letter-spacing:-.4px}.sub{font-size:11px;color:#657f8c;margin:0 0 12px}.callout{background:#edf7f5;border-left:4px solid #087e8b;border-radius:5px;padding:10px 12px;margin:12px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",Arial,sans-serif;font-size:11.5px;line-height:1.8}p{margin:10px 0}.small{font-size:9px;line-height:1.45;color:#607986}table{border-collapse:collapse;width:100%;font-size:10.4px;margin:12px 0}th{background:#1c4253;color:white;text-align:left;padding:8px 7px;font-size:9.5px}td{padding:8px 7px;border-bottom:1px solid #dce6eb;vertical-align:top}tr:nth-child(even){background:#f6f9fa}img{width:100%;display:block;margin:11px 0}.formula{border:1px solid #bad2dc;background:#f4f8fa;padding:10px;text-align:center;border-radius:6px;line-height:1.7;font-size:11px}code{font-size:11px}footer{position:absolute;left:13mm;right:13mm;bottom:8mm;border-top:1px solid #dce6eb;padding-top:7px;font-size:8px;color:#6a818e}footer b{float:right}@media print{body{background:white}}'''
 out=c.ROOT.parent.parent/'output/pdf/V137_Frozen_Continuity_and_Margin_Test.html';out.write_text('<!doctype html><meta charset="utf-8"><title>V137 Frozen Continuity and Margin Test</title><style>'+css+'</style>'+''.join(pages))
 md='''# V137: completed freeze / compare / margin-protection experiment

All three requested steps completed with frozen predeclared settings; no new mode met the all-scene/all-seed success criterion. Existing reference retained; no post-result tuning.

1. Freeze exact V129 continuity2226 parameters and buffers at every update; train only person1057 for60 updates, mean natural/probe identity BCE. 9 fold/seed checkpoints. Same identity masks as V135, no original labels changed.
2. Compare with no-headV129, all3V133 and bothV135 references using identical cached detections/raw trajectories, original974TRAINprefixframes and native evaluator. Stage2 metrics completed before Step3.
3. Freeze the Step1 person head; train continuity2226 for60 updates in matched refit/protected arms (18checkpoints). Both use natural continuity/source/rivalry/decision losses and teacher protection. Protected adds weight1 mean ReLU(A_V129-A_new) on allowed GTverified strictprior label1 edges with A_V129>0. Unknown/label0 not protected. Same starting state/data/optimizer. Soft loss, not runtime override or guarantee.

All27 checkpoints fixedfinal60; AdamW .001 /wd.0001 /clip5; no validation/checkpoint selection. YOLO,OSNet,base/no-match,bias,gates,decoder,norms remain fixed. Person head not retrained inStep3.

Combined seed1/2/3:
- V129 IDSW31/32/31; IDF1 73.562970/72.930298/72.416590.
- V135 split IDSW32/31/31; IDF1 73.481858/72.962743/72.416590.
- V137 frozen-person IDSW31/33/31; IDF1 73.562970/72.914076/72.416590.
- V137 refit AND margin-protected IDSW32/32/31; IDF1 73.481858/72.951928/72.416590.
- V133distill equals these refit/protected metrics. Other V133/control references retained in full CSV.
- Every combined result FN7822 FP770 Frag123.

Frame62 correct seed1 advantage: V129+.138001; frozenperson+.285257 (restored); refit-.035365; protected-.026661 (still no-match). HeldScene11 entirevideo remains excluded from fitting/teacherdata.
Wrongframe254 link remains accepted all new modes/seeds. Frozen-person seed2 adds unknown-label f28364->57 and changes f28667->57 to67->61; whole-prefix IDs+1/IDF1-.016222 vsV129. Those pairs remain conservatively unknown, not automatically wrong-person labels.

Protected versus matched refit: all9 scene/seed prediction files byte-identical. Training-fit margins below teacher reduce210->171 repeated edge observations (seeds80->74,65->53,65->44). These counts repeat cases across folds and are not IDSW counts. Both arms still have one repeated fitting-edge zero crossing inseed2. The added loss improves some fit margins without demonstrated held tracking improvement.

Registered primaryseed20261203 (seed3). Criteria: every scene/combined everyseed FN<=,IDSW<=,IDF1>= EACH V129/V133distill/V135split plus strictlowerprimarycombinedIDSW. No arm passes. No newbest/refit/deployment selected.

Scope: TRAIN MOT17 02/04/05/09/10/11/13 and Dance0001/0002/0006 only. Whole-video04/05/11 folds, repeated development prefix evaluation, not independent validation. No0016/0020 or protected/comparison access. Integrity:27branch-freeze checks,118original hashes,156exact reference metric rows,144independent nativeIDTPchecks; checkpoint/prediction locks beforemetrics.

Artifacts: results/tracking/stage2/metrics.csv; tracking/final/metrics.csv; deltas.csv; selection.json; candidate_scores.csv; changed_actions.csv; fit_protection.csv; fit_protection_summary.json; key_cases.json; integrity_checks.json; models/. Editable report/PDF in output/pdf/.
'''
 (c.H/'REPORT.md').write_text(md);print(out)
if __name__=='__main__':main()
