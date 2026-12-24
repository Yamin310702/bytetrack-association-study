import common135 as c
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=c.verify();rr=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in rr};selection=json.loads((c.OUT/'selection.json').read_text());diag=json.loads((c.OUT/'diagnosis.json').read_text());history=list(csv.DictReader(open(c.OUT/'training_history.csv')));cases=json.loads((c.OUT/'key_cases.json').read_text());pdf=c.ROOT.parent.parent/'output/pdf'
 names={'V129':'V129','V133_guard':'V133 V95-guard','V133_mask':'V133 mask','V133_distill':'V133 distill','continuity_only':'V135 continuity control','split_targets':'V135 split identity + continuity'}
 modes=list(names);colors={'V129':'#31495f','V133_distill':'#b487cb','continuity_only':'#e7ab45','split_targets':'#087e8b'}
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 fig,axs=plt.subplots(1,2,figsize=(10.2,3.2));x=np.arange(3)
 for i,mode in enumerate(colors):
  rows=[idx[f'{mode}_s{s}','COMBINED_SEQ'] for s in p['seeds']];vals=[int(r['IDSW']) for r in rows];xx=x+(i-1.5)*.19;axs[0].bar(xx,vals,.18,color=colors[mode],label=names[mode])
  for a,b in zip(xx,vals):axs[0].text(a,b+.4,str(b),ha='center',fontsize=8)
  delta=[float(r['IDF1'])-float(idx[f'V129_s{s}','COMBINED_SEQ']['IDF1']) for s,r in zip(p['seeds'],rows)];axs[1].plot(x,delta,'o-',color=colors[mode],label=names[mode],lw=1.6,alpha=.8)
 axs[0].set_ylim(0,37);axs[0].set_ylabel('ID switches');axs[0].set_title('Combined prefixes: fewer is better',fontweight='bold',fontsize=11);axs[1].axhline(0,color='#888',ls='--',lw=.8);axs[1].set_ylabel('IDF1 change vs same-seed V129 (points)');axs[1].set_title('Small, seed-dependent changes',fontweight='bold',fontsize=11)
 for ax in axs:ax.set_xticks(x,['Seed 1','Seed 2','Seed 3'])
 handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9);fig.tight_layout(rect=[0,.15,1,1]);fig.savefig(c.H/'combined_results.png');plt.close(fig)
 fig,ax=plt.subplots(figsize=(9.5,2.5))
 for seed,color in zip(p['seeds'],['#087e8b','#ad6da0','#dd9c37']):
  vals=[np.mean([float(r['identity_loss']) for r in history if r['mode']=='split_targets' and int(r['seed'])==seed and int(r['update'])==ep]) for ep in range(1,61)];ax.plot(range(1,61),vals,color=color,label=f'Seed {seed-20261200}')
 ax.set_xlabel('Fixed optimizer updates');ax.set_ylabel('Identity training BCE');ax.set_title('Person head learns its training target; tracking outputs still match control',fontsize=11,fontweight='bold');ax.legend(frameon=False,ncol=3);fig.tight_layout();fig.savefig(c.H/'identity_loss.png');plt.close(fig)
 def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
 def img(name):return '<img src="'+(c.H/name).as_uri()+'">'
 def page(n,title,sub,body):return f'<section><div class="eyebrow">V135 / SEPARATE IDENTITY &amp; CONTINUITY</div><h1>{title}</h1><p class="sub">{sub}</p>{body}<footer>Training-only development experiment | No protected-scene tuning <b>{n} / 3</b></footer></section>'
 pages=[]
 pages.append(page(1,'Two learning targets, two separate heads','Trained and evaluated. The requested all-seed improvement was not achieved.',
 '<div class="callout mm"><b>လူတူ/မတူ သင်တာနဲ့ ID အဟောင်းကို ပြန်သုံးသင့်/မသင့် သင်တာကို ခွဲပြီး train လုပ်ခဲ့ပါတယ်။</b> FN မတက်ပါ။ သို့သော် seed 1 မှာ ID switch တက်ပြီး IDF1 ကျတာကြောင့် V129 ကို အစားထိုးဖို့ မရွေးပါ။</div>'
 '<div class="cards"><div><strong>18</strong>trained checkpoints<br>3 seeds × 3 folds × 2 arms</div><div><strong>60</strong>fixed updates per checkpoint<br>No post-result epoch selection</div><div><strong>3,283</strong>trainable split-model parameters<br>Control: 2,226</div></div>'
 '<div class="flow"><b>Frozen YOLO / OSNet / raw tracks → existing context64 + source18</b></div><div class="branches"><div><b>Person identity head</b><br>context64 → 16 ReLU → 1<br><code>z_person</code><br><span>Same / different physical identity BCE<br>Original wrong-prior label is not “different person”</span></div><div><b>Prior-ID continuity branch</b><br>V129 source encoder + risk MLP<br><code>z_continuity</code><br><span>Original natural safe-prior action labels<br>Source conflict, no-match and teacher protection</span></div></div>'
 '<div class="flow"><code>z_action = z_continuity − stop_gradient(tanh(z_person))</code><br><code>candidate score = frozen base score − 4 × sigmoid(z_action)</code><br>Original no-match score, bias and global assignment remain fixed.</div>'
 '<p><b>Backpropagation:</b> person weights receive physical-identity BCE only. Prior-action / teacher losses do not flow into person weights. Continuity weights learn natural action safety. The fixed bounded identity contribution affects inference; it is not a calibrated same-person probability. YOLO and OSNet stay frozen.</p>'
 +table(['Separate targets','Natural training pool','Selected augmentation pool'],[['Person supervision','62 same-person / 588 different-person candidates','916 same / 1,710 different candidates'],['Wrong-prior handling','16 become person-positive while continuity stays 0; 2 mixed-history cases masked','No natural prior-ID target is invented'],['Ambiguity','Unknown identity and recent/tail mixed history masked for person loss','Unknown/mixed anchors and unselected edges masked']])+
 '<p class="small">Natural counts use the extended view only; each training fold excludes its entire held video. The 916 augmented histories reuse TRAIN video crops, not independent real occlusion episodes. Their supervision is used only by the person head. Original action labels/features/checkpoints are preserved.</p>'))
 rows=[]
 for mode in modes:
  a=[idx[f'{mode}_s{s}','COMBINED_SEQ'] for s in p['seeds']];rows.append([names[mode],' / '.join(r['IDSW'] for r in a),' / '.join(f'{float(r["IDF1"]):.3f}' for r in a),' / '.join(f'{float(r["HOTA"]):.3f}' for r in a)])
 pages.append(page(2,'Comparison with V129 and all three V133 arms','Same detections, same 974 prefix frames, same native evaluator. Seed order is 1 / 2 / 3.',
 img('combined_results.png')+
 table(['Model','ID switches ↓','IDF1 ↑','HOTA ↑'],rows)+
 '<p><b>Every combined result:</b> FN <b>7,822</b>, FP <b>770</b>, Frag <b>123</b>. This module changes IDs only; it keeps every output box and score, so FN reduction is not its mechanism.</p>'
 +table(['New split model vs V129','Seed 1','Seed 2','Seed 3'],[['Δ IDSW','+1','−1','0'],['Δ IDF1 (points)','−0.081112','+0.032445','0'],['Δ FN','0','0','0']])+
 '<div class="callout mm">Seed 2 တစ်ခုမှာ ကောင်းလာပေမယ့် seed 1 မှာ ဆိုးလာပါတယ်။ ဒါကြောင့် “V129 ထက် ပိုကောင်းပြီ” လို့ မပြောနိုင်ပါ။ V133 distill နဲ့ယှဉ်ရင် seed 2 မှာ switch 1 ခု လျော့ပြီး ကျန် seeds တူပါတယ်။ သို့သော် ကြိုတင်သတ်မှတ်ထားတဲ့ primary-seed improvement မရပါ။</div>'
 '<p class="small"><b>Decision rule, frozen before training:</b> FN must not increase, IDSW must not increase and IDF1 must not decrease in every scene + combined, all seeds, against V129 and every V133 arm; primary-seed combined IDSW must strictly improve. V135 fails this rule. It has no FN/IDF1/IDSW regressions against V133 distill, but no primary-seed IDSW improvement either. Against V133 guard/mask it also has scene/seed IDF1 failures. All per-scene, all-seed metrics and pairwise deltas are in CSV; no seed averaging is used for selection.</p>'))
 cr=[]
 for seed in p['seeds']:
  good=next(r for r in cases if r['mode']=='split_targets' and r['seed']==seed and r['frame']==62);bad=next(r for r in cases if r['mode']=='split_targets' and r['seed']==seed and r['frame']==254);cr.append([f'Seed {seed-20261200}',f'{good["identity_logit"]:+.3f} / {bad["identity_logit"]:+.3f}',f'{good["adjusted_advantage"]:+.3f} / {bad["adjusted_advantage"]:+.3f}',('Yes' if good['accepted'] else 'No')+' / '+('Yes' if bad['accepted'] else 'No')])
 pages.append(page(3,'What changed - and why it is not a new best model','Learned weights and changed scores do not necessarily change the selected matches.',
 img('identity_loss.png')+
 '<p><b>Matched ablation:</b> split model and continuity-only control produced <b>byte-identical predictions and identical re-link action sets in all 9 scene/seed pairs</b>. Person training BCE fell from 0.693 to approximately 0.401–0.408, and candidate advantages changed, but <b>0/313 eligible candidate advantage signs changed per seed</b>. The person branch has no demonstrated added tracking gain in this configuration.</p>'
 +table(['Split model','Person logits:<br>correct / wrong','Final advantages:<br>correct / wrong','Accepted:<br>correct / wrong'],cr)+
 '<p><b>Correct case:</b> Scene11 frame62, new17 → source6. Seed1 loses this verified correct link: V129 advantage +0.138 becomes −0.088. Scene11 IDSW rises by 1, IDF1 drops 0.507 points; combined IDF1 drops 0.081 points.</p>'
 '<p><b>Wrong case:</b> Scene05 frame254, new54 → source29 remains accepted in all seeds. The person head gives both this wrong, conflicted-source case and the correct frame62 case positive logits. Separation of label meanings therefore did not resolve this hard case. Source-conflicted cases were masked for person loss; continuity still received the original unsafe target.</p>'
 '<p><b>Seed2 improvement:</b> Scene05 IDSW −1 and IDF1 +0.308 points. Changed actions at frames21/291 have conservatively unknown pair labels, so they are not newly verified correct re-links. The whole-prefix metric gain is measured; a specific changed link is not declared safe from that alone.</p>'
 '<div class="callout mm">ဒီစမ်းသပ်ချက်က learning target ကို ပိုရှင်းစေပါတယ်။ ဒါပေမယ့် matching အဆုံးအဖြတ်ကို ပိုကောင်းအောင် မပြောင်းနိုင်သေးပါ။ လက်ရှိ reference ကို ဆက်ထားပြီး ဒီရလဒ်ကို limitation အဖြစ် တင်ပြသင့်ပါတယ်။ Training loss လျော့တာကို ID switch လျော့တာနဲ့ မတူကြောင်း ပြနိုင်ပါတယ်။</div>'
 '<p class="small"><b>Scope / verification:</b> TRAIN MOT17 02/04/05/09/10/11/13 and DanceTrack0001/0002/0006 only. Whole-video held04/05/11; evaluate prefixes367/292/315, repeatedly used development data, not independent validation. No0016/0020 or other protected/comparison access. 103 original input hashes verified; 48 reference metric rows exact; 54 native IDTP checks. Normalizers/base fixed; 18 updated heads; zero-init output equivalence and gradient isolation verified. No new threshold, epoch sweep, deployment refit or post-result setting adjustment.</p>'))
 css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#183746;background:#eaf0f3;font-family:Arial,"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:12px;line-height:1.5}section{width:210mm;height:297mm;background:white;padding:12mm 13mm 16mm;position:relative;page-break-after:always;overflow:hidden}section:last-child{page-break-after:auto}h1{font-size:25px;line-height:1.13;letter-spacing:-.5px;margin:9px 0}.eyebrow{font-size:9px;letter-spacing:1.3px;color:#087e8b;font-weight:bold}.sub{font-size:11px;color:#637d88;margin:0 0 13px}.callout{background:#edf7f5;border-left:4px solid #087e8b;border-radius:5px;padding:10px 12px;margin:12px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",Arial,sans-serif;line-height:1.85;font-size:11.8px}.cards{display:flex;gap:10px;margin:13px 0}.cards>div{flex:1;border:1px solid #d6e3e9;padding:10px;border-radius:6px;font-size:10px;color:#59717f}.cards strong{font-size:27px;display:block;color:#087e8b}.flow{background:#f4f8fa;border:1px solid #bfd4df;border-radius:6px;text-align:center;padding:10px;font-size:11px;line-height:1.7}.branches{display:flex;gap:12px;margin:12px 0}.branches>div{flex:1;border:2px solid #087e8b;border-radius:8px;padding:10px;text-align:center;line-height:1.65}.branches>div+div{border-color:#9a6eaf}.branches span{display:block;color:#677c88;font-size:10px;margin-top:7px}code{font-size:11px}img{display:block;width:100%;margin:11px 0}p{margin:10px 0}.small{font-size:9.4px;line-height:1.45;color:#5c7480}table{border-collapse:collapse;width:100%;font-size:10.5px;margin:12px 0}th{background:#1c4152;color:white;text-align:left;padding:9px 7px;font-size:9.5px}td{padding:9px 7px;border-bottom:1px solid #dce7ec;vertical-align:top}tr:nth-child(even){background:#f6f9fa}footer{position:absolute;bottom:8mm;left:13mm;right:13mm;border-top:1px solid #dce7ec;padding-top:7px;font-size:8px;color:#6d818c}footer b{float:right}@media print{body{background:white}}'''
 out=pdf/'V135_Separate_Identity_and_Continuity.html';out.write_text('<!doctype html><meta charset="utf-8"><title>V135 Separate Identity and Continuity</title><style>'+css+'</style>'+''.join(pages))
 md='''# V135: separate physical identity from prior-ID continuity

Completed real backpropagation experiment. Primary split model did NOT meet the predeclared all-scene/all-seed criteria versus V129 and all V133 arms; retain the existing reference. No settings changed after results.

- 3 paired seeds x 3 whole-video folds x 2 arms =18 trained models, fixed60 updates, AdamW .001/weight decay.0001/clip5. No epoch selection from metrics or validation.
- Split: V129 continuity2226 + new person MLP64->16ReLU->1 (1057), total3283 trainable. Fixed action risk = continuity_logit - stop_gradient(tanh(person_logit)); original downward score penalty4sigmoid, no-match/bias/decoder unchanged. Person receives identity BCE only, no prior-action gradients. This is head training; YOLO/OSNet remain frozen.
- Identity labels:62 natural positives/588 negatives (extended view), 916 probe positives/1710 negatives;16 clean wrong-prior cases now identity1 but original continuity0;2 mixed-history wrong-prior cases masked. Original arrays/labels unchanged. Ambiguity is masked, not negative. Synthetic labels train only identity, not natural prior-continuity.
- Continuity: original natural action/source/temporal/decision objectives plus V129 GTverified correct natural teacher protection/distillation5. No synthetic continuity targets. Matched control uses the same continuity protocol but no person branch/loss.
- FN7822 / FP770 / Frag123 unchanged for every combined row.
- V129 IDSW31/32/31, IDF1 73.562970/72.930298/72.416590.
- V133 distill IDSW32/32/31, IDF1 73.481858/72.951928/72.416590.
- V135 both arms IDSW32/31/31, IDF1 73.481858/72.962743/72.416590.
- Split vs continuity control: all9 scene/seed output files byte-identical and re-link action sets identical. Scores do change, but0/313 eligible advantage signs change per seed. Identity training BCE .693->.401-.408 is not tracking improvement.
- V129 differences: seed1 Scene11 lost correct f62 new17->old6, IDSW+1, IDF1-.506586 (combined-.081112). Seed2 Scene05 IDSW-1, IDF1+.307929 (combined+.032445); changed-pair labels remain unknown. Seed3 unchanged. Wrong f254 new54->old29 remains acceptedall3; person logit is positive for both correct/wrong examples.
- V135 has no metric regressions against V133distill, but the primary seed does not strictly lower IDSW, so predeclared success remainsfalse. All3 V133 arms are retained in complete CSV comparisons.

Scope: TRAIN only MOT17 02/04/05/09/10/11/13; DanceTrack0001/0002/0006. Entire held video04/05/11 excluded from training;974 repeated-development prefix frames assessed. No DanceTrack0016/0020 or other protected/comparison tuning, no independent-validation claim. Verified103 original hashes,48 reference rows and54 native IDTP checks.

Artifacts: results/tracking/train/metrics.csv; deltas.csv; selection.json; changed_actions.csv; candidate_scores.csv; diagnosis.json; training_history.csv; integrity_checks.json; models/. PDF in output/pdf/.

Implementation compatibility records: NumPy2 pickle numeric module alias for NumPy1.26 Torch reader; missing required prediction checksum sidecars supplied; one closing bracket repaired in supplemental analysis runner. Original frozen protocol/training/model scripts remained unchanged; no model/trajectory/settings altered by these repairs.
'''
 (c.H/'REPORT.md').write_text(md);print(out)
if __name__=='__main__':main()
