"""Mechanism report with exact decision-boundary and fixed-branch diagnostics."""
import common136 as c
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=c.verify();S=json.loads((c.OUT/'score_assignment_summary.json').read_text());K=json.loads((c.OUT/'key_case_decomposition.json').read_text());I=json.loads((c.OUT/'f62_seed1_reference_intervention.json').read_text());seed=p['seeds'][0];good=[next(r for r in K if r['seed']==s and r['frame']==62) for s in p['seeds']];a=good[0];bad=next(r for r in K if r['seed']==seed and r['frame']==254)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 fig,ax=plt.subplots(figsize=(9.5,3.1));bottom=np.zeros(3);x=np.arange(3)
 groups=[('Alias excluded',[r['alias_blocked_edges'] for r in S],'#b8c5cd'),('Base advantage <=0',[r['base_advantage_nonpositive_active'] for r in S],'#516b80'),('Penalty rejects',[r['base_advantage_positive_active']-r['split_positive_active'] for r in S],'#e4ab49'),('Positive candidate',[r['split_positive_active'] for r in S],'#087e8b')]
 for label,v,col in groups:
  ax.barh(x,v,left=bottom,color=col,label=label,height=.58)
  for i,n in enumerate(v):
   if n>=14:ax.text(bottom[i]+n/2,i,str(n),ha='center',va='center',color='white' if col in ['#516b80','#087e8b'] else '#183746',fontsize=10)
  bottom+=np.array(v)
 ax.set_yticks(x,['Seed 1','Seed 2','Seed 3']);ax.invert_yaxis();ax.set_xlim(0,330);ax.set_xlabel('313 structurally allowed candidate edges per seed');ax.set_title('Most score changes occur away from an available positive decision',fontsize=11,fontweight='bold');handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9);fig.tight_layout(rect=[0,.24,1,1]);fig.savefig(c.H/'decision_funnel.png');plt.close(fig)
 fig,ax=plt.subplots(figsize=(9.5,2.9));labels=['V129','Continuity control','V135 without person\n(same V135 continuity weights)','V135 full','V135 ideal maximum\nperson term = +1'];values=[a['V129_advantage'],a['control_advantage'],a['muted_advantage'],a['split_advantage'],a['best_possible_person_advantage']];cols=['#087e8b','#b588b5','#b8c5cd','#d35a73','#e4ab49'];ax.barh(range(5),values,color=cols);ax.axvline(0,color='#223b4b',lw=1);ax.set_yticks(range(5),labels);ax.invert_yaxis();ax.set_xlim(-.68,.23);ax.set_xlabel('Matching advantage; must be >0 before assignment');ax.set_title('Scene11 / frame62 / seed1 / correct new17 -> source6',fontsize=11,fontweight='bold')
 for y,v in enumerate(values):ax.text(v+(.009 if v>=0 else -.009),y,f'{v:+.4f}',ha='left' if v>=0 else 'right',va='center',fontsize=10)
 fig.tight_layout();fig.savefig(c.H/'f62_boundary.png');plt.close(fig)
 def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
 def img(name):return '<img src="'+(c.H/name).as_uri()+'">'
 def page(n,title,sub,body):return '<section><div class="eyebrow">V136 / READ-ONLY V135 MECHANISM AUDIT</div><h1>'+title+'</h1><p class="sub">'+sub+'</p>'+''.join(body)+f'<footer>Training scenes only | No retraining or parameter selection <b>{n} / 3</b></footer></section>'
 pages=[]
 pages.append(page(1,'Scores move, but the decision stays on the same side','All 27 V129 / control / split factual scene-seed arrays were reproduced exactly.',[
 '<div class="callout mm"><b>Score ပြောင်းတာနဲ့ match ပြောင်းတာ မတူပါ။</b> Candidate အများစုက base score နိမ့်ပြီး no-match အောက်မှာပဲ ရှိနေပါတယ်။ တချို့ကိုလည်း ID အသုံးပြုပြီးသားဖြစ်လို့ decoder က ပယ်ထားပါတယ်။</div>',
 img('decision_funnel.png'),
 table(['Decoder funnel / edges','Seed 1','Seed 2','Seed 3'],[['Structurally allowed',313,313,313],['Alias exclusion',71,86,72],['Actually decoder-eligible',242,227,241],['Base advantage <=0',222,204,225],['Positive after penalty',17,17,14],['Globally selected re-links',15,16,14],['Control -> split sign changes',0,0,0],['Final matching changes',0,0,0]]),
 '<p><b>Fixed score rule:</b> <code>A = b - 4 sigmoid(z_action)</code>, where <code>b = base candidate - no_match - bias</code>. The penalty is nonnegative. A candidate with <b>b <=0 cannot become a positive match</b> through this correction. Among available candidates, that accounts for 222/242, 204/227 and 225/241 edges (about 90-93%).</p>',
 '<p>Person-induced score changes did not cross the zero boundary relative to the separately trained control: <b>0/313 sign changes per seed</b>. Raw candidate top ranks changed 2 / 4 / 0 times, all among candidates below no-match. Row-best choices including no-match and global assignments stayed identical.</p>',
 '<p class="small">The two V135 arms also have equal causal alias states before every decoder step. Alias-exclusion reasons are source already aliased or source already used. Positive candidate edges can still compete for a query/source, so positive-edge counts are not the number of accepted matches. These are candidate observations in 974 development-prefix frames, not independent people or episodes.</p>'
 ]))
 pages.append(page(2,'Why seed 1 loses the correct frame-62 re-link','The correct source reaches matching. Its score loses to no-match; this is not a candidate-gate rejection.',[
 img('f62_boundary.png'),
 table(['Seed1 calculation','Value'],[['Base advantage b','+0.411612'],['V129 risk logit / penalty / final advantage','-2.611485 / 0.273612 / +0.138001'],['V135 continuity logit z_c','-1.134784'],['Person term tanh(z_p)','+0.811367 (supports same-person)'],['Fused risk z_c - person term','-1.946151'],['Final V135 penalty / advantage','0.499895 / -0.088282 -> no-match']]),
 '<p><b>Compensation at this case:</b> relative to the continuity-only control, V135 continuity risk moves <b>+0.867880</b>; the person term subtracts <b>0.811367</b>. The remaining <b>+0.056513</b> risk makes the final advantage slightly worse than control (-0.064081 -> -0.088282). The continuity-only control also rejects it; this is not a newly lost match relative to that control.</p>',
 '<div class="callout mm">Person head က “လူတူ” လို့ အားပေးနေပါတယ်။ ဒါပေမယ့် continuity penalty က ပိုများနေတော့ နောက်ဆုံး score က 0 အောက်ကျပြီး မချိတ်တော့ပါဘူး။ ဒီ case မှာ အခြား candidate ကို မှားရွေးတာ မဟုတ်ဘဲ no-match ကို ရွေးတာပါ။</div>',
 '<p><b>Analytic ceiling:</b> accepting needs <code>z_action < logit(b/4) = -2.165376</code>. It therefore needs a person term <b>>1.030592</b>, but <code>tanh</code> is bounded by 1. Even its ideal maximum gives advantage <b>-0.011434</b>. With these fixed continuity weights and coefficient, improving only the person head cannot restore this link.</p>',
 '<p class="small">Source6 is decoder-eligible and is the best candidate for new17. Other eligible candidates remain far below0; source9/13 are alias-excluded. Seed2/3 have larger base advantages0.863669/0.643052, and full-model advantages+0.306411/+0.143171, so they keep the correct link. Scores are model logits/advantages, not detector-confidence probabilities.</p>'
 ]))
 pages.append(page(3,'The person head is active, but adds no measured gain','A frozen-branch intervention distinguishes its contribution from the separately trained control.',[
 table(['Diagnostic','Observed result'],[['Mute person term; keep V135 continuity weights','Correct frame62 re-links disappear in seeds2/3. Wrong frame254 re-link disappears in seed3. One unknown-label alternative also changes.'],['Restore only the archived correct frame62 action, seed1','All 2,205 Scene11 prefix output rows become exactly V129 again; 167 output-ID rows differ from V135.'],['Teacher protection for held Scene11 model','Entire Scene11 excluded from its fitting/teacher collection; frame62 has no direct training or protection target.']]),
 '<p><b>Single-decision evidence:</b> the fixed offline reference-action intervention restores the complete Scene11 seed1 V129 output, so that missed frame62 alias is sufficient to explain the observed Scene11 regression (IDSW5 ->6; IDF1 -0.507 points). The 167 rows are changed output-ID entries, not 167 people or verified correct detections. This intervention is a diagnostic that uses a known reference action; it is not a runtime fix.</p>',
 '<p><b>The wrong frame254 case remains:</b> seed1 person logit is +1.072 for wrong source29 and +1.131 for correct frame62 source6. Both receive same-person support. The wrong source has mixed identity history; those mixed cases are masked for physical-identity loss, while original continuity supervision remains. This is a training-coverage limitation; the audit does not establish it as the sole cause.</p>',
 '<p>There is also a conditional bound on that wrong frame254 seed1 link: even the strongest different-person term (-1) leaves advantage <b>+0.301423</b>. Changing only the person head with fixed continuity weights cannot reject it either. Both key seed1 cases therefore need continuity/base-to-penalty calibration to change, not just better person classification.</p>',
 '<div class="callout mm"><b>ပို train လုပ်ရုံနဲ့ ဖြေရှင်းမယ်လို့ မဆိုနိုင်ပါ။</b> လက်ရှိ checkpoint မှာ person branch ရဲ့ အားပေးနိုင်တဲ့ အကန့်အသတ်နဲ့ continuity penalty scale မကိုက်သေးပါ။ နောက် experiment တစ်ခုလုပ်ရင် ဒီ calibration နဲ့ correct-match protection ကို ဦးတည်သင့်ပါတယ်။ ဒီ audit မှာတော့ settings မပြောင်းထားပါ။</div>',
 '<h2>What is established, and what remains open</h2>',
 '<p>The score boundary and frozen branch contribution are verified. The exact training-loss component responsible for continuity drift is <b>not isolated</b>; that would require a controlled training ablation. The current result does not prove the architecture can never improve, or that larger coefficients would be safe. Keep the existing reference and report V135 as an unsuccessful development experiment.</p>',
 '<p class="small"><b>Scope and integrity:</b> registered TRAIN MOT17 02/04/05/09/10/11/13 and Dance0001/0002/0006 only. Replay only original TRAIN04/05/11 prefixes; no Dance0016/0020 or protected/comparison tuning. 111 original data/model hashes unchanged;27 factual arrays exact; no training or threshold search. The registered primary seed is seed3 (20261203); a separate focused seed1 diagnostic supplies the intervention result reported here. All counterfactual outputs are marked diagnostic-only. CSVs retain every candidate, eligibility reason, branch logit, bounded ceiling and changed action.</p>'
 ]))
 css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#e9eff2;color:#193746;font-family:Arial,"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:12px;line-height:1.5}section{width:210mm;height:297mm;position:relative;background:white;padding:12mm 13mm 16mm;page-break-after:always;overflow:hidden}section:last-child{page-break-after:auto}.eyebrow{font-size:9px;color:#087e8b;font-weight:bold;letter-spacing:1.4px}h1{font-size:25px;line-height:1.15;margin:9px 0;letter-spacing:-.5px}h2{font-size:14px;color:#087e8b;margin:12px 0 5px}.sub{font-size:11px;color:#667f8c;margin:0 0 12px}p{margin:10px 0}.callout{border-left:4px solid #087e8b;border-radius:5px;background:#edf7f5;padding:10px 12px;margin:12px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",Arial,sans-serif;font-size:11.8px;line-height:1.85}.small{font-size:9.5px;line-height:1.48;color:#607986}img{width:100%;display:block;margin:11px 0}table{border-collapse:collapse;width:100%;font-size:11px;margin:12px 0}th{background:#1c4253;color:white;text-align:left;font-size:10px;padding:9px 7px}td{padding:9px 7px;border-bottom:1px solid #dbe6eb;vertical-align:top}tr:nth-child(even){background:#f6f9fa}code{font-size:11px}footer{position:absolute;left:13mm;right:13mm;bottom:8mm;font-size:8px;border-top:1px solid #dbe6eb;color:#6a818c;padding-top:7px}footer b{float:right}@media print{body{background:white}}'''
 pdf=c.ROOT.parent.parent/'output/pdf';out=pdf/'V136_Person_Head_and_Frame62_Audit.html';out.write_text('<!doctype html><meta charset="utf-8"><title>V136 Person Head and Frame62 Audit</title><style>'+css+'</style>'+''.join(pages))
 md='''# V136: why V135 changes scores but not matches

Read-only TRAIN-only audit, zero models trained or settings tuned. No DanceTrack0016/0020 or other protected/comparison data.

## Stable decisions

- Original974TRAINprefixes; all27 factual V129/control/split scene-seed arrays reproduced exactly. Registered primary seed is20261203; requested seed1 is20261201.
- Raw structurally allowed313 edges per seed. Alias-blocked71/86/72; decoder-eligible242/227/241. Baseadvantage<=0 on222/204/225 available edges, so the downward-only4sigmoid penalty cannot make them positive.
- Positive full-model candidates17/17/14; actual globally selected15/16/14. Control-vs-split sign changes0/313 each seed; row-top including no-match changes0; globalmatchingchanges0.
- Candidate-only top ranks change2/4/0 times, all below no-match. Unchanged matches follow stable score signs/eligibility/assignment; there is no universal cancellation of every score change.

## Frame62 seed1 exact mechanism

Correct new17->source6 is structurally and decoder eligible, best available candidate, no rival/collision causing rejection.

b=.4116123915; V129z=-2.61148548, penalty=.2736115, A=+.13800088.
Controlz=-2.00266433, A=-.06408140; splitcontinuityz=-1.13478386; personlogit=1.13101768, tanh=.81136727; fusedz=-1.94615114; penalty=.49989459; A=-.08828220.

Continuity shift versus control +.86788046 is largely offset by person term-.81136727; residual unsafe shift+.05651319. Control already loses this link.

Acceptability boundary z<logit(b/4)=-2.16537614. Required person term>1.03059227 exceeds tanh bound1. With continuity fixed, even bestpossibleperson gives A=-.01143440. Person-only improvement cannot fix this checkpoint's rejection. Seeds2/3 have b=.86366892/.64305234 and A=.30641070/.14317083; keep correct match.

## Interventions and limits

- Same split continuity weights, mute person: correct f62 links vanish in seeds2/3; wrong f254 link vanishes in seed3; an unknown-label alternative changes. The head is active in the jointly adapted model, despite no extra gain over separately trained control. No counterfactual model is selected/promoted.
- Focused seed1 reference-action intervention only at f62 restores every Scene11 prefix output to V129 exactly (2205rows;167 output-ID entries changed fromV135). Hence one missed alias is sufficient for the Scene11 IDSW+1/IDF1-.506586 regression. These are output-ID rows, not167 people/correct matches. Offline known-reference intervention is not a GT-free runtime solution.
- EntireScene11 held out from each model's training/teacher collection. No directf62protectiontarget for the held11 model.
- Wrong f254 source29 gets positive person logit1.072 inseed1; conflicted source histories are masked for physical-ID supervision, while continuity retains known unsafe labels. Coverage gap is not proved sole cause.
- Wrong f254seed1 remains positive even with strongest different-person term-1 (A=.30142291): fixedcontinuity/personbound also prevents person-only rejection.
- Which exact loss component caused continuity drift is not isolated. Future controlled calibration/protection ablation is a hypothesis, not performed or validated here. No coefficient/threshold sweep or extra training.

Artifacts in results/: candidate_mechanism.csv, bounded_head_analysis.csv, query_mechanism.csv, score_assignment_summary.json, f62_all_candidates.csv, teacher_scope.json, identity_mask_coverage.json, person_muted_action_changes.csv, f62_seed1_reference_intervention.json, integrity_checks.json. Source model/data/settings hashes verified111; original code/weights unchanged.

Implementation note: initial offline intervention used the registered primaryseed3; focused seed1 intervention was run separately and is the result reported above. Original factual replays unaffected; correction recorded in intervention_seed_correction.json.
'''
 (c.H/'REPORT.md').write_text(md);print(out)
if __name__=='__main__':main()
