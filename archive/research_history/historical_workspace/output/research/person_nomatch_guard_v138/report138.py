"""Readable causal diagnosis and bounded claims for the tested runtime guard."""
import common138 as c
import csv,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=c.verify();R=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));idx={(r['variant'],r['sequence']):r for r in R};K=list(csv.DictReader(open(c.OUT/'key_guard_scores.csv')));D=json.loads((c.OUT/'causal_intervention_results.json').read_text());G=json.loads((c.OUT/'guard_result.json').read_text());assert G['passes_requested_development_goal']
 def pick(seq,s,f,n,o):return next(r for r in K if (r['scene'],int(r['seed']),int(r['frame']),int(r['new_ID']),int(r['old_ID']))==(seq,s,f,n,o))
 bad=pick('MOT17-05-FRCNN',p['seed2'],283,64,57);good=pick('MOT17-11-FRCNN',p['seeds'][0],62,17,6)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 fig,axes=plt.subplots(1,2,figsize=(9.6,2.8))
 for ax,r,title in zip(axes,[bad,good],['Seed2 / frame283 / new64 -> source57','Seed1 / frame62 / correct new17 -> source6']):
  v=[float(r[k]) for k in ['prior_advantage','frozen_advantage','guard_advantage']];ax.bar(range(3),v,color=['#546d81','#c6687c','#087e8b'],width=.6);ax.axhline(0,color='#294653',lw=1);ax.set_xticks(range(3),['V129','Frozen-person','Guard']);ax.set_title(title,fontweight='bold',fontsize=10);ax.set_ylabel('Matching advantage');ax.set_ylim(min(-.10,min(v)-.04),max(v)+.075)
  for i,a in enumerate(v):ax.text(i,a+(.006 if a>=0 else -.009),f'{a:+.4f}',ha='center',va='bottom' if a>=0 else 'top',fontsize=10)
 fig.tight_layout();fig.savefig(c.H/'guard_preserves_f62.png');plt.close(fig)
 def table(head,rows):return '<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
 def img(name):return '<img src="'+(c.H/name).as_uri()+'">'
 def page(n,title,sub,parts):return '<section><div class="eyebrow">V138 / EARLY RE-LINK AND NO-MATCH GUARD</div><h1>'+title+'</h1><p class="sub">'+sub+'</p>'+''.join(parts)+f'<footer>TRAIN development only | Fixed rule; no retraining <b>{n} / 2</b></footer></section>'
 pages=[]
 pages.append(page(1,'The extra switch starts with an earlier ID reservation','Scene05, seed2: the switch is counted at frame286, but the causal decision is frame283.',[
 '<div class="callout mm">Frame 283 မှာ person head က V129 ပယ်ထားတဲ့ <b>64 → 57</b> ကို လက်ခံစေပါတယ်။ နောက် frame 286 မှာ လူအမှန် ပြန်ပေါ်လာပေမယ့် ID57 ကို သုံးပြီးသားဖြစ်လို့ အခြား ID61 ကို ချိတ်သွားတာပါ။</div>',
 '<div class="timeline"><div><b>Frame259-261</b><br>CLEAR follows GT26 as ID57.<br>Then this trajectory is missed.</div><div><b>Frame283</b><br>New64, matched to GT25, takes ID57.<br>V129 -0.064810 → person +0.036920.</div><div><b>Frame286</b><br>New67 matches GT26.<br>Source57 score +2.005287 is blocked as already used.<br>Fallback source61 +0.652473 is selected.</div></div>',
 '<p><b>Observed switch:</b> GT26 changes from its old ID57 to ID61 at frame286. The correct-looking source57 candidate has the largest score but fails alias eligibility; Kalman position prediction or insufficient candidate score is not the immediate cause of that rejection.</p>',
 '<h2>Fixed offline interventions isolate the cause</h2>',
 table(['Seed2 diagnostic only','Combined IDSW','Combined IDF1','Exact V129 prefixes'],[['Original V137 frozen-person',33,'72.914076','2 / 3']]+[[{'diag_skip283':'Block only frame283 64 → 57','diag_skip28661':'Block only frame286 67 → 61','diag_skip_both':'Block both decisions'}[r['mode']],r['IDSW'],f'{r["IDF1"]:.6f}',f'{r["exact_V129_prefixes"]} / 3'] for r in D]),
 '<p>Blocking the early frame283 re-link restores the complete Scene05 output to V129. Blocking only the frame286 fallback leaves GT26 with a new ID67 and still counts a switch; it does not recover the old identity. Combined IDF1 can nevertheless improve because global identity matching and switch counts measure different aspects.</p>',
 table(['Scene05 seed2','V137 frozen-person','Guard / V129'],[['IDSW','10','9'],['IDF1','65.640236','65.794201'],['FN','1,132','1,132']]),
 '<p class="small">GT25/GT26 here are native CLEAR output correspondences used offline for diagnosis. The conservative two-crop/source supervision for the frame283/286 pairs remains unknown (-1); no training label was changed. Frame-specific blocks are causal diagnostics only and are not used by the proposed runtime rule.</p>'
 ]))
 rows=[]
 for mode,label in [('V129','V129'),('V137_frozen','V137 frozen-person'),('no_match_guard','Frozen-person + guard')]:
  r=[idx[f'{mode}_s{s}','COMBINED_SEQ'] for s in p['seeds']];rows.append([label,' / '.join(x['IDSW'] for x in r),' / '.join(f'{float(x["IDF1"]):.3f}' for x in r),' / '.join(f'{float(x["HOTA"]):.3f}' for x in r)])
 pages.append(page(2,'One GT-free guard prevents this regression','All three seeds keep the correct frame62 recovery; FN does not increase and IDF1 does not decrease.',[
 '<div class="formula"><b>Use V129’s existing no-match boundary</b><br><code>A0 = V129 candidate score - no_match - bias</code><br>If <code>A0 &lt;= 0</code>, cap the person-fused score at the V129 score.<br>Otherwise, keep the person-fused score unchanged.</div>',
 '<p>This prevents person support alone from making a V129-rejected pair positive. It uses the already frozen V129 continuity branch inside V137, current/past features and the existing zero boundary. No GT, frame/ID exception, new threshold, training or checkpoint change is used by the guard.</p>',
 img('guard_preserves_f62.png'),
 table(['Combined; seed1 / seed2 / seed3','IDSW ↓','IDF1 ↑','HOTA ↑'],rows),
 '<p><b>Combined FN:</b> 7,822 for every method/seed; FP770 and Frag123 also unchanged. Seed2 improves <b>IDSW33 →32</b> and <b>IDF1+0.016222 points</b> relative to V137 frozen-person. Seeds1/3 stay unchanged. Every scene + combined, all seeds, passes FN/IDSW non-increase and IDF1 non-decrease against both V129 and V137 frozen-person.</p>',
 '<p><b>Frame62 correct re-link:</b> all3 seeds still accept new17 → source6, with advantages <b>+0.285257 / +0.659632 / +0.510126</b>. The seed1 V129 advantage is already positive (+0.138001), so the guard permits the person boost there.</p>',
 '<div class="callout mm"><b>ဒီ evaluation မှာ regression ကို တားနိုင်ပါပြီ။</b> ဒါပေမယ့် guarded outputs က V129 နဲ့ pair 9 ခုလုံး အတိအကျတူနေပါတယ်။ ဒါကြောင့် “V137 ထက် ပြန်ကောင်းလာတယ်” လို့ ပြောနိုင်ပြီး “V129 ထက် performance အသစ်တက်လာတယ်” လို့တော့ မပြောနိုင်ပါ။</div>',
 '<p class="small"><b>Limits / reproducibility:</b> same974TRAINprefixframes04/05/11, with3 frozen seed models each; rule motivated by Scene05 inspection, not independent validation. It also vetoes potentially useful future re-links that V129 scores nonpositive. Raw newly positive candidates vetoed2/1/0 per seed; some are already alias-ineligible. Test broader untouched data before any general claim. Registered TRAIN MOT17 seven scenes and Dance0001/0002/0006 only; no0016/0020 or protected/comparison access.81 original hashes unchanged;18 reference arrays and24 metric rows exact;36 native IDTP checks. All predictions locked before metrics. Guard code: adapter138.py / GuardAdapter. Diagnostic blocks remain separate; existing deployment/reference files are unchanged.</p>'
 ]))
 css='''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#193847;font-family:Arial,"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:12px;line-height:1.5}section{width:210mm;height:297mm;position:relative;background:white;padding:12mm 13mm 16mm;page-break-after:always;overflow:hidden}section:last-child{page-break-after:auto}.eyebrow{font-size:9px;color:#087e8b;letter-spacing:1.3px;font-weight:bold}h1{font-size:25px;line-height:1.15;margin:9px 0;letter-spacing:-.5px}h2{font-size:14px;color:#087e8b;margin:14px 0 5px}.sub{font-size:11px;color:#66808b;margin:0 0 12px}.callout{padding:10px 12px;border-left:4px solid #087e8b;background:#edf7f5;border-radius:5px;margin:12px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",Arial,sans-serif;line-height:1.85;font-size:11.8px}.timeline{display:flex;flex-direction:column;gap:9px;margin:14px 0}.timeline>div{border:1px solid #bfd5df;border-radius:6px;background:#f4f8fa;padding:10px 13px}.timeline b{color:#087e8b}table{border-collapse:collapse;width:100%;font-size:10.5px;margin:12px 0}th{background:#1c4253;color:white;text-align:left;font-size:9.5px;padding:9px 7px}td{padding:9px 7px;border-bottom:1px solid #dae6eb;vertical-align:top}tr:nth-child(even){background:#f6f9fa}p{margin:10px 0}.small{font-size:9.4px;line-height:1.45;color:#607986}.formula{border:1px solid #bfd5df;border-radius:7px;background:#f4f8fa;text-align:center;padding:10px;font-size:11px;line-height:1.8}code{font-size:11px}img{width:100%;display:block;margin:10px 0}footer{position:absolute;left:13mm;right:13mm;bottom:8mm;border-top:1px solid #dae6eb;padding-top:7px;font-size:8px;color:#6c828e}footer b{float:right}@media print{body{background:white}}'''
 out=c.ROOT.parent.parent/'output/pdf/V138_Early_ID_Reservation_and_Guard.html';out.write_text('<!doctype html><meta charset="utf-8"><title>V138 Early ID Reservation and Guard</title><style>'+css+'</style>'+''.join(pages))
 md='''# V138: prevent the V137 frozen-person seed2 regression

Completed TRAIN-only causal audit and one frozen GT-free guard test. No training or threshold search. No0016/0020 or protected/comparison access.

## Cause

Scene05 seed2: prior native GT26 is ID57 atframes259-261. Atf283 person support changes new64->old57 advantage fromV129-.064810 to+.036920. NativeCLEAR follows new64 asGT25; conservative pair label remainsunknown.
Atf286 new67->old57 scores+2.005287, butsource57isalreadyusedinalias64->57, so decoder disallows it. Fallbackold61+.652473 chosen; nativeGT26 changes fromID57toID61, extraIDSW at286. This is early alias/source reservation with downstream eligibility, not inadequate correct-candidate score.

Offline interventions (diagnostic only): skipf283alone restores all3seed2prefixes toV129 exactly: combinedIDs32/IDF172.930298. Skipf28661only stillIDs33 (GT26takesraw67), despiteIDF172.930298. Skipboth equals skipf283. Do not deploy case/frame blocks or flip unknown training labels.

## GT-free guard

A0=V129 candidate-no_match-bias, computed from same frozenV129continuity insideV137.
IfA0<=0, score_guard=min(score_fused,score_V129); otherwise score_guard=score_fused. Existing0boundary; no new parameter/GT/frame-IDspecialcase. Identity can still boost/rerank baseline-positive pairs. Original weights/decoder/outputsboxes fixed.

CombinedIDs(seed1/2/3): V13731/33/31 ->guard31/32/31; V12931/32/31.
IDF1: V13773.562970/72.914076/72.416590 ->guard73.562970/72.930298/72.416590, equalV129.
AllcombinedFN7822,FP770,Frag123. Scene05seed2IDs10->9,IDF165.640236->65.794201,FN1132unchanged.
Guardpasses every scene+combined, everyseed non-increasingFN/IDSW andnon-decreasingIDF1 againstbothV129andV137, strictlowerseed2IDs vsV137.
Correctf62new17->old6 acceptedall3, advantages+.285257/+.659632/+.510126 unchanged fromV137. Seed1V129adv+.138001 alreadypositive, so guard permits boost.

All9guard output arrays equalV129 exactly. This prevents V137's regression; it is NOT improved tracking beyond V129 or independentvalidation. Newly positive raw edges vetoed2/1/0; some alias-ineligible. The rule can block useful new re-links that V129rejects; no claim of safe recall on otherdata.

Scope: original974TRAINprefixframes04/05/11,3frozenfoldseeds; registeredTRAINMOT7andDance0001/0002/0006. Rule motivated byScene05 diagnosis.81originalhashesunchanged,18referencearrays/24metricrowsexact,36nativeIDTPchecks,model/predictionlocksbeforemetrics. No existing deployment/referencefiles changed.

Artifacts: adapter138.py GuardAdapter (runtime rule), DiagnosticAdapter (separate offline interventions); results/tracking/train/metrics.csv;deltas.csv;guard_result.json;GT_output_timeline.csv;alias_causal_traces.json;guard_candidate_events.csv;causal_intervention_results.json;changed_actions.csv;integrity_checks.json.
'''
 (c.H/'REPORT.md').write_text(md);print(out)
if __name__=='__main__':main()
