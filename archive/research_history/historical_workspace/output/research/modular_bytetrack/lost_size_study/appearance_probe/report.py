"""Burmese stage-one separability report with actual detector-crop illustrations."""
import importlib.util,json,os,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/appearance_probe_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import common as a
spec=importlib.util.spec_from_file_location('probe_report_encoder',a.ENCODER/'encoder.py');encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)


def table(rows,keys):
 import html
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'
def boolean(v):return str(v)=='True'


def illustrations(queries,pairs,ranking):
 split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());groups=defaultdict(list)
 for p in pairs:groups[p['query_id']].append(p)
 qmap={q['query_id']:q for q in queries};chosen=[]
 for name,want in [('appearance_helped',lambda r:r['EMA_correct']=='1' and r['IoU_correct']=='0'),('appearance_failed',lambda r:r['EMA_correct']=='0' and r['IoU_correct']=='1')]:
  examples=[r for r in ranking if boolean(r['mixed']) and want(r)]
  if not examples:continue
  r=examples[0];q=qmap[r['query_id']];pp=[p for p in groups[r['query_id']] if boolean(p['appearance_valid'])];positive=max((p for p in pp if p['label']=='1'),key=lambda p:float(p['cosine_ema']));negative=max((p for p in pp if p['label']=='0'),key=lambda p:float(p['cosine_ema']))
  scene=q['sequence'];info=split[scene]
  with np.load(a.SOURCE/'cache'/(scene+'.npz')) as z:boxes,offsets=z['boxes'],z['offsets']
  crops=[]
  for title,idx,pair in [('Last high crop (EMA also uses older crops)',int(q['gallery_source_detection_row']),None),('Same-person candidate',int(positive['global_detection_row']),positive),('Hardest other-person candidate',int(negative['global_detection_row']),negative)]:
   frame=int(np.searchsorted(offsets,idx,side='right'));original=info['first_original_frame']+frame-1;image=cv2.imread(str(Path('/Users/yaminmyataung/Downloads/MOT17/train')/scene/'img1'/f'{original:06d}.jpg'));assert image is not None;crop=encoder.crop(image,boxes[idx,:4]);assert crop is not None
   h,w=crop.shape[:2];ratio=min(310/w,340/h);v=cv2.resize(crop,(max(1,round(w*ratio)),max(1,round(h*ratio))));panel=np.full((450,360,3),247,np.uint8);y=100+(340-v.shape[0])//2;x=(360-v.shape[1])//2;panel[y:y+v.shape[0],x:x+v.shape[1]]=v
   lines=[title,f'Original frame {original} / detection row {idx}']
   if pair is not None:lines.append(f"GT {pair['candidate_gt']} | cosine {float(pair['cosine_ema']):.3f} | IoU {float(pair['IoU']):.3f}")
   else:lines.append(f"Track T{q['track_id']} | source GT {q['source_gt']}")
   for i,line in enumerate(lines):cv2.putText(panel,line,(9,23+i*25),cv2.FONT_HERSHEY_SIMPLEX,.43,(30,55,65),1,cv2.LINE_AA)
   crops.append(panel)
  filename=name+'.jpg';cv2.imwrite(str(a.OUT/filename),np.hstack(crops));chosen.append(dict(name=name,image=filename,query_id=q['query_id'],gallery_quality=q['gallery_quality'],positive_row=positive['global_detection_row'],negative_row=negative['global_detection_row']))
 a.save(a.OUT/'illustrative_queries.json',chosen);return chosen


def main():
 checks=json.loads((a.OUT/'checks.json').read_text());queries=a.read(a.OUT/'all_queries.csv');pairs=a.read(a.OUT/'candidate_pairs.csv');ranking=a.read(a.OUT/'query_ranking.csv');metrics=a.read(a.OUT/'separability_metrics.csv');strata=a.read(a.OUT/'stratified_metrics.csv');summary=metrics[0]
 primary={q['query_id']:q for q in queries if boolean(q['primary_query'])};labeled=[p for p in pairs if p['query_id'] in primary and p['label'] in ['0','1'] and boolean(p['appearance_valid'])]
 fig,axes=plt.subplots(1,2,figsize=(12,4.5))
 for label,color,title in [('1','#178a82','Same person'),('0','#b45d77','Nearby other person')]:
  p=[x for x in labeled if x['label']==label];axes[0].hist([float(x['cosine_ema']) for x in p],bins=np.linspace(-1,1,41),density=True,alpha=.55,color=color,label=f'{title} (n={len(p)})')
 axes[0].set_xlabel('Cosine similarity / not a calibrated probability');axes[0].set_ylabel('Density');axes[0].legend();axes[0].set_title('EMA gallery: labeled local candidate pairs',loc='left',fontweight='bold')
 vals=[float(summary[k+'_mixed_top1_pct']) for k in ['IoU','last_high','EMA']];axes[1].bar(['IoU','Last-high cosine','EMA cosine'],vals,color=['#7f93ab','#9977bd','#178a82']);axes[1].set_ylim(0,110);axes[1].set_ylabel('Correct top-1 (%)');axes[1].set_title(f"Mixed labeled queries only (n={summary['mixed_queries']})",loc='left',fontweight='bold')
 for i,v in enumerate(vals):axes[1].text(i,v+2,f'{v:.1f}%',ha='center')
 fig.tight_layout();fig.savefig(a.OUT/'separability.png',dpi=150);plt.close(fig)
 pool_metrics=[]
 for pool in ['broad','strict_F1_eligibility']:
  grouped=defaultdict(list)
  for pair in labeled:
   if pool=='broad' or boolean(pair['strict_F1_eligible']):grouped[pair['query_id']].append(pair)
  mixed=[q for q in grouped.values() if any(p['label']=='1' for p in q) and any(p['label']=='0' for p in q)]
  r=dict(pool=pool,mixed_queries=len(mixed))
  for method,key in [('EMA','cosine_ema'),('last_high','cosine_last_high'),('IoU','IoU')]:
   correct=sum(max(q,key=lambda x:(float(x[key]),float(x['IoU']),-int(x['global_detection_row'])))['label']=='1' for q in mixed);r[method+'_correct']=correct;r[method+'_top1_pct']=f'{100*correct/len(mixed):.2f}' if mixed else ''
  pool_metrics.append(r)
 a.write(a.OUT/'candidate_pool_metrics.csv',pool_metrics)
 gallery=Counter(q['gallery_quality'] for q in primary.values());anypos=sum(int(q['positive_any_unique_detection'])>0 for q in primary.values());broadpos=sum(int(q['positive_broad_unique_detection'])>0 for q in primary.values());strictpos=sum(int(q['positive_strict_unique_detection'])>0 for q in primary.values())
 accuracy_difference=float(summary['EMA_mixed_top1_pct'])-float(summary['IoU_mixed_top1_pct'])
 outcome=f"Mixed queries မှာ EMA appearance top-1 က IoU ထက် {accuracy_difference:+.2f} percentage points ပြောင်းပါတယ်။"
 explanation='Appearance က crowded local candidates ကို ရွေးရာမှာ အသုံးဝင်နိုင်တဲ့ အထောက်အထား ရပါတယ်။ ဒါပေမယ့် actual tracker ထဲမှာ အကျိုးရှိကြောင်း မစစ်ရသေးပါ။' if accuracy_difference>0 else 'ဒီ cohort မှာ EMA appearance ရဲ့ top-1 selection က IoU ကို မကျော်ပါ။ နောက်ထပ် head မသင်ခင် crop quality၊ gallery contamination နဲ့ failure cases ကို ဦးစားပေးစစ်သင့်ပါတယ်။'
 formatted=[]
 for r in metrics:
  row={k:v for k,v in r.items()}
  for k in ['EMA_pair_AUROC','last_high_pair_AUROC','IoU_pair_AUROC','EMA_mixed_top1_pct','last_high_mixed_top1_pct','IoU_mixed_top1_pct']:
   if row[k]!='':row[k]=f'{float(row[k]):.3f}'
  formatted.append(row)
 full=[]
 for name in ['EMA','last_high','IoU']:
  c=Counter(r[name+'_full_winner'] for r in ranking);full.append(dict(method=name,**c))
 examples=illustrations(queries,pairs,ranking)
 example_html=''.join(f'<p><b>{q["name"]}</b> · {q["query_id"]} · gallery: {q["gallery_quality"]}</p><img src="{q["image"]}" alt="Actual detector crops for an illustrative appearance ranking query">' for q in examples)
 a.save(a.OUT/'stage1_findings.json',dict(primary_queries=913,mixed_queries=int(summary['mixed_queries']),positive_any_unique_detection_queries=anypos,positive_broad_queries=broadpos,positive_strict_queries=strictpos,
  EMA_top1_pct=float(summary['EMA_mixed_top1_pct']),IoU_top1_pct=float(summary['IoU_mixed_top1_pct']),EMA_minus_IoU_pp=accuracy_difference,EMA_pair_AUROC=float(summary['EMA_pair_AUROC']),tracking_improvement_not_tested=True))
 doc=f'''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>F1 + Frozen OSNet — Appearance Separability Probe</title><style>
 *{{box-sizing:border-box}}body{{margin:0;background:#edf3f5;color:#203d49;font:16px/1.95 'Myanmar MN','Noto Sans Myanmar',sans-serif}}main{{max-width:1140px;margin:auto;padding:32px 22px}}header{{background:#244957;color:white;padding:34px;border-radius:24px}}h1{{font-size:30px;line-height:1.6}}h2{{font-size:23px;color:#14787c}}section{{background:white;margin-top:22px;padding:28px;border-radius:20px}}p{{max-width:990px}}.tag{{color:#9de0d3;font:13px/1.6 sans-serif;letter-spacing:1px}}.callout{{background:#e4f3ef;border-left:5px solid #178a82;padding:18px}}.note{{background:#fff4e6;border-left:5px solid #cc814a;padding:18px}}.eq{{background:#eef1f9;padding:20px;font:15px/1.9 monospace;overflow:auto}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font:14px/1.65 sans-serif}}th,td{{padding:11px;text-align:right;border-bottom:1px solid #dce5e8;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef7f6}}img{{max-width:100%;height:auto}}a{{color:#087b87}}small{{color:#627c85}}</style><main>
 <header><div class="tag">STAGE 1 · CURRENT YOLOv8n CROPS · FROZEN PRETRAINED OSNet</div><h1>Lost track အတွက်<br>Appearance က လူတူ/မတူကို ခွဲပေးနိုင်သလား?</h1><p>Neural matching head အသစ် မသင်ခင်၊ လက်ရှိ detection boxes မှ visual features ထုတ်ပြီး မူလ F1 tracker ရဲ့ lost cases ပေါ်မှာ ခွဲနိုင်စွမ်းကို စစ်ထားပါတယ်။</p></header>
 <section><div class="callout">Stage2 whole-tracker စမ်းသပ်မှုလည်း ပြီးပါပြီ။ <a href="tracking_baseline/report_my.html">IDF1 / HOTA / IDSW / FP / FN / Frag နှင့် motion-only controls ကြည့်ရန်</a>။ အောက်ပါ report က stage1 input-signal probe အတွက်သာ ဖြစ်ပါတယ်။</div></section><section><h2>၁။ ရလဒ်ကို အရင်ကြည့်မယ်</h2><div class="callout">{outcome}<br>{explanation}</div><img src="separability.png" alt="Measured cosine distributions and mixed-query ranking"><p>ဒီ stage မှာ OSNet weights ကို train/fine-tune မလုပ်ပါ။ Matching decisions မပြောင်းပါ။ F1 output file က scene ၇ ခုလုံး မူလရလဒ်နဲ့ byte-for-byte တူပါတယ်။ ဒါကြောင့် ဒီဇယားကို IDSW လျော့လာပြီဆိုတဲ့ evidence အဖြစ် မသုံးသင့်ပါ။</p></section>
 <section><h2>၂။ ဘာကို အသစ်လုပ်ထားသလဲ?</h2><p>အရင် YOLOX boxes အတွက် features တွေကို ပြန်မသုံးပါ။ <b>လက်ရှိ YOLOv8n cached detection row တစ်ခုချင်းစီအတွက် full box crop အသစ်</b> လုပ်ပြီး OSNet features ထုတ်ထားပါတယ်။ Pretrained checkpoint တစ်ခုတည်းကိုသာ reuse လုပ်ထားပါတယ်။</p><div class="eq">Raw YOLOv8n box → clipped full detector crop → RGB 128×256<br>ImageNet normalization → frozen OSNet x0.25 → 512D L2-normalized vector<br>No GT crop / no GT input / no future image / no backbone fine-tuning</div><p>OSNet က authors ရဲ့ pretrained model ပါ။ ကိုယ်တိုင်ရေးထားတဲ့ neural architecture လို့ မဆိုပါ။ ယခု ကိုယ်တိုင်တည်ဆောက်ထားတာက detector-feature alignment၊ causal track gallery နဲ့ identity-separability evaluation ဖြစ်ပါတယ်။ Checkpoint/source hashes နဲ့ image hashes တွေ စစ်ထားပါတယ်။</p></section>
 <section><h2>၃။ Track gallery ဘယ်လိုတည်ဆောက်သလဲ?</h2><p>Track birth မှာ crop feature တစ်ခုနဲ့ စတင်ပါတယ်။ High-score observation ≥0.60 ရတဲ့ high/confirmation match မှာသာ gallery update လုပ်ပါတယ်။ Low-score match နဲ့ recovery observation တွေက gallery ကို မပြင်ပါ။ Query frame မတိုင်မီက features များသာ သုံးပါတယ်။</p><div class="eq">gallery_new = normalize(0.9 × gallery_old + 0.1 × high_score_feature)<br>cosine = gallery · current_detection_feature<br>Control 1: last high-score feature cosine<br>Control 2: F1 matching IoU</div><p>Cosine မြင့်တာက visual similarity မြင့်တာကို ဆိုလိုပါတယ်။ <b>Cosine 0.8 = လူတူနိုင်ခြေ 80%</b> လို့ မဆိုလိုပါ။ EMA gallery မှာ အရင်မှားချိတ်ထားတဲ့လူရဲ့ feature ပါနေရင် အမှားဆက်ဖြစ်နိုင်ပါတယ်။</p></section>
 <section><h2>၄။ Candidates ကို ဘယ်လိုရွေးသလဲ?</h2><p>Lost track ရဲ့ F1 predicted center အနီးက detections ကို ရွေးပါတယ်။ x/y distance ကို နောက်ဆုံး box width/height နဲ့ normalize လုပ်ပြီး distance ≤2 သတ်မှတ်ပါတယ်။ Width/height ratios ကို 0.25–4 အတွင်း ကန့်သတ်ပါတယ်။ Candidate ရွေးတဲ့ rule မှာ GT မသုံးပါ။</p><p>ဒီ broad motion pool က F1 IoU gate အပြင်က candidates တွေကိုပါ စစ်ဖို့ ဖြစ်ပါတယ်။ မူလ F1 high IoU .30၊ low IoU .50 / gap1 eligibility ကို field သီးခြားနဲ့ မှတ်ထားပါတယ်။ Candidate ဖြစ်တာနဲ့ recovery ခွင့်ပြုလိုက်တာ မဟုတ်ပါ။</p></section>
 <section><h2>၅။ လူတူ/မတူ label ဘယ်လိုပေးသလဲ?</h2><p>မူလ audit ရဲ့ pre-matching lost states 4,357 ခုလုံးကို ပြန်စစ်ပါတယ်။ Source identity နဲ့ current GT ကို ယုံကြည်စွာ သတ်မှတ်နိုင်တဲ့ 913 queries ကို primary cohort အဖြစ်ထားပါတယ်။ Candidate raw box က marked pedestrian GT တစ်ခုတည်းနဲ့ IoU≥0.5 ရှိရင် label ပေးပါတယ်။ Source GT တူရင် positive၊ အခြား GT ဆိုရင် hard negative ပါ။</p><p>Ignored GT overlap၊ multiple-GT ambiguity၊ GT support မရှိတဲ့ candidate တွေကို known other person လို့ မသတ်မှတ်ပါ။ Pair classification မှာ label မပေးဘဲ full-candidate ranking diagnostics ထဲမှာ unknown အဖြစ် ဆက်သိမ်းထားပါတယ်။ GT labels ကို scoring/galleries/candidate rules ထဲ မသုံးပါ။</p></section>
 <section><h2>၆။ ရွေးစရာ မှန်တဲ့ box ရှိသလား?</h2>{table([dict(scope='Any current detection, unique same-GT label',queries=anypos),dict(scope='Inside broad motion candidate pool',queries=broadpos),dict(scope='Inside original F1 geometric/gap gate',queries=strictpos)],['scope','queries'])}<p>Denominator က primary lost queries 913 ခုပါ။ GT box ရှိပေမယ့် detection မရှိရင် appearance က box အသစ် မဖန်တီးနိုင်ပါ။ Unique-GT label လိုအပ်တဲ့ ဒီ coverage က အရင် raw GT-IoU coverage နဲ့ အဓိပ္ပာယ်နည်းနည်း ကွာပါတယ်။</p></section>
 <section><h2>၇။ အမှန်တကယ် ယှဉ်ပြိုင်ရတဲ့ mixed queries</h2><p>Mixed query ဆိုတာ appearance feature valid ဖြစ်ပြီး labeled same-person candidate အနည်းဆုံးတစ်ခု၊ nearby other-person candidate အနည်းဆုံးတစ်ခု ရှိတဲ့ case ပါ။ ရွေးချယ်မှု ခက်တဲ့ ဒီ cases တွေမှာ top-1 ကို နှိုင်းယှဉ်ထားပါတယ်။</p>{table(formatted,['sequence','primary_queries','labeled_pairs','positive_pairs','negative_pairs','mixed_queries','IoU_mixed_top1_pct','last_high_mixed_top1_pct','EMA_mixed_top1_pct','EMA_pair_AUROC'])}<p>Candidate pool ကို ခွဲကြည့်လျှင်:</p>{table(pool_metrics,['pool','mixed_queries','IoU_correct','IoU_top1_pct','last_high_correct','last_high_top1_pct','EMA_correct','EMA_top1_pct'])}<p>Strict F1 eligibility က before-assignment geometric/gap eligibility ပါ။ အခြား active tracks နဲ့ stage competition ကို ဒီ table က မတွက်ပါ။ Broad pool မှာ ကောင်းလာတာကို strict-gate tracker တန်းကောင်းလာမယ်လို့ မယူဆသင့်ပါ။</p><p>Pair AUROC က pair scores ကို ခွဲနိုင်စွမ်းပါ။ Pairs တွေက track/person တစ်ခုတည်းကနေ ထပ်တလဲလဲလာနိုင်တာကြောင့် independent samples မဟုတ်ပါ။ Pooled AUROC ကို secondary diagnostic အဖြစ်သာ သုံးပါတယ်။ Per-scene results နဲ့ mixed-query top1 ကို အတူကြည့်ရပါတယ်။</p></section>
 <section><h2>၈။ Unknown candidates တွေပါ ရှိတဲ့အခါ</h2>{table(full,['method','same_GT','other_GT','unknown_candidate_GT','no_valid_candidate'])}<p>ဒီဇယားက primary query 913 ခုအတွက် broad pool ထဲက valid candidate ကို အမြင့်ဆုံး score နဲ့ ရွေးကြည့်ထားတဲ့ diagnostic ပါ။ No-match threshold မသတ်မှတ်ရသေးပါ။ Unknown winner ကို အမှန်/အမှားဟု မသတ်မှတ်နိုင်ပါ။ ဒီ forced top1 decision ကို tracker ထဲ deploy မလုပ်ထားပါ။</p><div class="note">Labeled candidates ပဲယူတဲ့ mixed top1 က ပိုရှင်းလင်းတဲ့ subset ပါ။ Runtime မှာ unknown/background/ambiguous crops တွေပါ ရှိနိုင်တာကြောင့် အဲဒီ accuracy ကို whole-video tracking accuracy လို့ မဖော်ပြပါနဲ့။</div></section>
 <section><h2>၉။ Gallery နဲ့ gap အလိုက်</h2>{table([dict(gallery_quality=k,queries=v) for k,v in gallery.items()],['gallery_quality','queries'])}{table(strata,['stratum','group','queries','mixed_queries','IoU_mixed_top1_pct','last_high_mixed_top1_pct','EMA_mixed_top1_pct'])}<p>Gallery quality ကို GT နဲ့ offline audit လုပ်ထားတာသာဖြစ်ပြီး runtime filtering မလုပ်ထားပါ။ Primary result မှာ contaminated/unknown galleries ကို ဖယ်ထားခြင်း မရှိပါ။ Clean-gallery result တစ်ခုတည်းကို ရွေးပြထားတာ မဟုတ်ပါ။</p></section>
 <section><h2>၁၀။ Actual detector-crop examples</h2><p>အောက်ပါ examples က mixed queries ထဲမှ appearance-helped / appearance-failed case တစ်ခုစီကို chronology အလိုက် ပထမဆုံး ရွေးပြထားတာပါ။ Aggregate scores ရွေးချယ်ဖို့ မသုံးထားပါ။ ဘယ်ဘက်ပုံက last-high crop ဖြစ်ပြီး EMA gallery တစ်ခုလုံးရဲ့ ပုံမဟုတ်ပါ—EMA မှာ အရင် high crops တွေပါ ပါပါတယ်။</p>{example_html}</section>
 <section><h2>၁၁။ နောက်တစ်ဆင့် ဘာလုပ်မလဲ?</h2><p>{explanation}</p><p>Appearance signal အသုံးဝင်ရင် မူလ F1 + ရိုးရိုး appearance association ကို အရင် whole-sequence စမ်းသပ်သင့်ပါတယ်။ Motion candidate gate၊ gallery update နဲ့ unmatched option ကို သတ်မှတ်ပြီး settings ကို inner scenes နဲ့သာ ရွေးရပါမယ်။ ဒီ baseline အကျိုးရှိကြောင်း တွေ့မှ ကိုယ်ပိုင် candidate-ranking MLP + no-match ကို သင်သင့်ပါတယ်။</p><p>အရင် YOLOX+OpenCV pipeline ရဲ့ OSNet+MLP result တွေက baseline ထက် တည်ငြိမ်စွာ မကောင်းခဲ့တာကို မဖုံးထားပါ။ ယခု probe က လက်ရှိ YOLOv8n + own F1 pipeline ရဲ့ input signal ကို သီးခြားစစ်တာပါ။ အရင်နဲ့ detector/tracker ကွာလို့ raw tracking scores တန်းမနှိုင်းယှဉ်သင့်ပါ။</p></section>
 <section><h2>၁၂။ Professor ကို ပြောနိုင်တဲ့ အကျဉ်း</h2><p>“ဆရာ၊ motion GRU တစ်ခုတည်းက လူဘယ်သူလဲဆိုတာ မခွဲနိုင်တဲ့အတွက် pretrained appearance features ကို လက်ရှိ YOLOv8n crops မှာ အသစ်ထုတ်ပြီး စစ်ခဲ့ပါတယ်။ Backbone ကို freeze လုပ်ထားပြီး gallery ကို အရင် frame high-score observations နဲ့သာ တည်ဆောက်ပါတယ်။ {outcome} ဒီ result က appearance separability အတွက် evidence သာဖြစ်ပြီး tracking improvement ကို မစစ်ရသေးပါ။”</p></section>
 <section><h2>Files / provenance</h2><p><a href="candidate_pairs.csv">All local candidate pairs</a> · <a href="all_queries.csv">All lost queries</a> · <a href="query_ranking.csv">Per-query ranking</a> · <a href="separability_metrics.csv">Scene metrics</a> · <a href="stratified_metrics.csv">Stratified results</a></p><p><a href="feature_inventory.csv">New feature inventory</a> · <a href="plan.json">Frozen plan</a> · <a href="checks.json">Checks</a> · <a href="stage1_findings.json">Findings</a> · <a href="appearance_probe_evidence.zip">Source + evidence bundle</a></p><p>Primary encoder source: <a href="https://github.com/KaiyangZhou/deep-person-reid">Authors deep-person-reid repository</a>. Frozen checkpoint and source hashes are recorded in plan.json. Existing inspected scene windows are development data, not untouched holdout.</p></section></main></html>'''
 (a.OUT/'report_my.html').write_text(doc)
 with zipfile.ZipFile(a.OUT/'appearance_probe_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(a.HERE.glob('*.py')):z.write(p,'source/'+p.name)
  for name in ['plan.json','checks.json','extraction_checks.json','feature_inventory.csv','all_queries.csv','candidate_pairs.csv','query_ranking.csv','separability_metrics.csv','stratified_metrics.csv','candidate_pool_metrics.csv','stage1_findings.json','illustrative_queries.json','report_my.html','separability.png']:
   z.write(a.OUT/name,'results/'+name)
  for q in examples:z.write(a.OUT/q['image'],'results/'+q['image'])
 print(outcome,explanation);print(a.OUT/'report_my.html')


if __name__=='__main__':main()
