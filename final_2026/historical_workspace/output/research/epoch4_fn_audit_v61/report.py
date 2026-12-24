from pathlib import Path
import json,csv,gzip,collections,statistics,os,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v61')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';SEEDS=[20261201,20261202,20261203]
LABELS={
 'low_score_no_verified_source':('Low score / no verified source','Low-score box ရှိသော်လည်း confirmed source ကို အတည်မပြုနိုင်'),
 'new_track_waiting_confirmation':('New birth awaits confirmation','High-score box မှ track အသစ်ဖန်တီးပြီး confirmation စောင့်'),
 'historical_source_uncertain':('Historical source uncertain','အရင် source history ရှိသော်လည်း လက်ရှိ identity မသေချာ'),
 'tentative_requires_high_score':('Tentative needs high score','Tentative track ကို low-score box ဖြင့် confirm မလုပ်'),
 'matching_IoU_gate':('Verified source: IoU gate','Verified source ရှိသော်လည်း matching IoU gate မဖြတ်'),
 'confirmation_IoU_gate':('Tentative: confirmation IoU','Tentative source ၏ confirmation IoU gate မဖြတ်'),
 'low_score_gap_scope_exceeded':('Low-score gap > 4','Low-score recovery gap 4 ကို ကျော်နေ'),
 'positive_edge_assignment_competition':('Positive edge: competition','Positive score ရှိသော်လည်း one-to-one assignment ပြိုင်ဆိုင်မှု'),
 'source_used_in_earlier_stage':('Source used earlier','Source track ကို အရင် stage မှာ အခြား box နှင့် ချိတ်ပြီး'),
 'expired_source_low_score_no_birth':('Expired source / low box','Source track ဖျက်ပြီး low-score box က track အသစ် မဖန်တီးနိုင်'),
 'learned_nonpositive_reward':('Verified source: score ≤ 0','Verified source / IoU ဖြတ်ပြီး learned reward ≤0 ဖြင့် ပယ်'),
 'geometry_fallback_nonpositive_reward':('Geometry fallback score ≤0','Geometry fallback score ≤0'),
 'emitted_but_native_FN':('Output / evaluator mismatch','Output ရှိပြီး evaluator FN ဖြစ်သည့် case'),
 'confirmation_assignment_competition':('Confirmation competition','Confirmation assignment ပြိုင်ဆိုင်မှု')}
BOX_LABELS={'all_eligible_rows_fail_IoU':('All eligible rows fail IoU','ရှိသော eligible rows အားလုံး IoU gate မဖြတ်'), 'birth_waiting_confirmation':('Birth awaits confirmation','Track အသစ် ဖန်တီးသော်လည်း confirmation စောင့်'), 'no_eligible_track_rows':('No eligible rows','Box ကို စဉ်းစားမည့် eligible track row မရှိ'), 'positive_edges_not_assigned':('Positive edges lose assignment','Positive edges ရှိသော်လည်း assignment မရ'), 'all_allowed_edges_nonpositive':('Allowed edges score ≤0','Gate ဖြတ်သော edges အားလုံး score ≤0'), 'emitted_output':('Output exists','Output ရှိ')}
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 cases=[json.loads(s) for s in gzip.open(OUT/'cases.jsonl.gz','rt')];assert len(cases)==8159;clean=[r for r in cases if r['coverage']=='clean_useful_detection_present'];coverage=collections.Counter(r['coverage'] for r in cases);primary=collections.Counter(r['category'] for r in clean);dispositions=collections.Counter(r['box_disposition'] for r in clean);activation=json.loads((OUT/'activation_summary.json').read_text());per_seed=[]
 for s in SEEDS:
  r=[x for x in cases if x['seed']==s];cc=collections.Counter(x['coverage'] for x in r);pp=collections.Counter(x['category'] for x in r if x['coverage']=='clean_useful_detection_present');per_seed.append(dict(seed=s,FN=len(r),coverage=dict(cc),primary=dict(pp)))
 table_rows=[dict(category=k,total_person_frames=v,mean_over_seeds=v/3,percent_of_clean=100*v/len(clean)) for k,v in primary.most_common()]
 with (OUT/'stage_counts.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(table_rows[0]));w.writeheader();w.writerows(table_rows)
 summary=dict(total_FN_across_seeds=len(cases),mean_FN=len(cases)/3,coverage=dict(coverage),clean_supported_FN=len(clean),clean_supported_percent_all=100*len(clean)/len(cases),source_qualified_primary_counts=dict(primary),detector_centric_disposition_counts=dict(dispositions),per_seed=per_seed,verified_confirmed_source_cases=sum(r['verified_live_sources']>0 for r in clean),weak_only_clean_support=sum(r['weak_only_clean_support'] for r in cases),activation=activation,policy_changes=False,independent_confirmation=False,causal_limit='One primary route perclean FN bypredeclaredfurthest-evidenced route; alternativetags retained. Sourceverified conservatively fromlast2observations+gallery. Noverifiedsourceisnotproofnotrackexists. Localblock countsarenot interventionbenefits orrecoverableFN bounds.')
 verified=collections.Counter(r['category'] for r in clean if r['verified_live_sources']>0);summary['verified_source_primary_counts']=dict(verified);assert sum(verified.values())==126
 save(OUT/'summary.json',summary)
 fig,axs=plt.subplots(1,2,figsize=(14,6),layout='constrained')
 covkeys=['no_normal_geometric_detection','geometric_only_uncertain_crop','clean_useful_detection_present'];covnames=['No box at IoU ≥0.5','Geometric support; uncertain crop','Clean useful box present'];colors=['#b97b72','#c4a05b','#178e87'];bottom=np.zeros(3)
 for k,l,col in zip(covkeys,covnames,colors):
  vv=np.array([r['coverage'].get(k,0) for r in per_seed]);axs[0].bar([0,1,2],vv,bottom=bottom,label=l,color=col);bottom+=vv
 axs[0].set_xticks([0,1,2],['Seed 1','Seed 2','Seed 3']);axs[0].set_ylabel('FN person-frames');axs[0].set_title('Every FN accounted for');axs[0].legend(fontsize=8)
 pp=primary.most_common();axs[1].barh(range(len(pp)),[v/3 for k,v in pp],color='#178e87');axs[1].set_yticks(range(len(pp)),[LABELS.get(k,(k,k))[0] for k,v in pp],fontsize=8);axs[1].invert_yaxis();axs[1].set_xlabel('Mean FN cases over three seeds');axs[1].set_title('Clean useful-box cohort: source-qualified route')
 for i,(k,v) in enumerate(pp):axs[1].text(v/3+2,i,f'{v/3:.1f}',va='center',fontsize=8)
 axs[1].set_xlim(0,max(v for k,v in pp)/3*1.14);fig.suptitle('V61 · Epoch4 FN audit · 636 reused development frames per seed\nDescriptive trace, unchanged decisions; counts are not guaranteed recoverable FN',fontsize=13);fig.savefig(OUT/'FN_overview.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,4),layout='constrained');dd=dispositions.most_common();ax.barh(range(len(dd)),[v/3 for k,v in dd],color='#597b9a');ax.set_yticks(range(len(dd)),[BOX_LABELS[k][0] for k,v in dd],fontsize=10);ax.invert_yaxis();ax.set_xlabel('Mean clean-supported FN cases');ax.set_title('Actual box disposition · Source identity not assumed')
 for i,(k,v) in enumerate(dd):ax.text(v/3+3,i,f'{v/3:.1f}',va='center')
 ax.set_xlim(0,max(v for k,v in dd)/3*1.14);fig.savefig(OUT/'box_dispositions.png',dpi=160);plt.close(fig)
 # Deterministic illustrative examples; no policy selection or counterfactual outputs.
 acts={(int(r['seed']),r['sequence'],int(r['frame']),int(r['gt_id'])):r for r in read(OUT/'activation_history.csv')};examples=[];used=set();example_categories=['low_score_no_verified_source','new_track_waiting_confirmation','tentative_requires_high_score','matching_IoU_gate','confirmation_IoU_gate','low_score_gap_scope_exceeded','learned_nonpositive_reward','positive_edge_assignment_competition']
 for category in example_categories:
  pool=sorted([r for r in clean if r['category']==category and r['frame']>1],key=lambda r:(r['sequence'],r['frame'],r['gt_id'],r['seed']));pool=[r for r in pool if (r['sequence'],r['frame'],r['gt_id']) not in used]
  if not pool:continue
  r=pool[len(pool)//2];used.add((r['sequence'],r['frame'],r['gt_id']));pr=r['primary'];path=Path('/Users/yaminmyataung/Downloads/MOT17/train')/r['sequence']/'img1'/f'{r["original_frame"]:06d}.jpg';im=np.asarray(Image.open(path).convert('RGB'));boxes=[('GT person',r['GT_box'],'#24bd8b')]
  if 'det_box' in pr:boxes.append(('Useful detection',pr['det_box'],'#e8a73d'))
  if 'prediction' in pr:boxes.append(('Source KF matching box',pr['prediction'],'#a583dd'))
  arr=np.asarray([b for _,b,_ in boxes]);h,w=im.shape[:2];x0=max(0,int(arr[:,0].min())-90);y0=max(0,int(arr[:,1].min())-90);x1=min(w,int(arr[:,2].max())+90);y1=min(h,int(arr[:,3].max())+90)
  if x1-x0<300:x0=max(0,x0-(300-(x1-x0))//2);x1=min(w,x0+300)
  if y1-y0<300:y0=max(0,y0-(300-(y1-y0))//2);y1=min(h,y0+300)
  fig,(ax,text)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.3,1]},layout='constrained');ax.imshow(im[y0:y1,x0:x1],extent=[x0,x1,y1,y0]);handles=[]
  for name,b,col in boxes:
   patch=Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=col,lw=2.2,label=name);ax.add_patch(patch);handles.append(patch)
  ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.axis('off');ax.legend(handles=handles,loc='upper left',fontsize=8);text.axis('off');a=acts[(r['seed'],r['sequence'],r['frame'],r['gt_id'])];lines=[r['sequence'],f'Original frame {r["original_frame"]} · local {r["frame"]}',f'Seed {r["seed"]} · GT {r["gt_id"]}', '',LABELS.get(category,(category,))[0],f'Detection score: {pr.get("det_score",0):.4f}',f'Detection / GT IoU: {pr.get("GT_IoU",0):.4f}',f'Verified confirmed sources: {r["verified_live_sources"]}',f'Tentative sources: {r["tentative_sources"]}',f'Historical uncertain: {r["historical_uncertain_sources"]}',f'Ever geometric high box: {a["ever_high_geometric_box"]}']
  if 'track_id' in pr:lines.append(f'Source / new track ID: {pr["track_id"]}')
  if 'track_detection_IoU' in pr:lines.append(f'Source / detection IoU: {pr["track_detection_IoU"]:.4f} (min {pr["minimum"]:.2f})')
  if 'gap' in pr:lines.append(f'Missed frames: {pr["gap"]}')
  if 'reward' in pr:lines.extend([f'Prior: {pr["prior"]:.4f}',f'Pair correction: {pr["pair_correction"]:.4f}',f'No-match score: {pr["no_match_score"]:.4f}',f'Actual net reward: {pr["reward"]:.4f}'])
  lines.extend(['','Observed trace only; no rule changed.']);text.text(0,1,'\n'.join(lines),va='top',fontsize=10);fig.suptitle('Epoch4 FN: '+LABELS.get(category,(category,))[0],fontsize=13);file=f'example_{category}.png';fig.savefig(OUT/file,dpi=140);plt.close(fig);examples.append(dict(category=category,file=file,case=r))
 save(OUT/'examples.json',[dict(category=e['category'],file=e['file'],seed=e['case']['seed'],sequence=e['case']['sequence'],original_frame=e['case']['original_frame'],gt_id=e['case']['gt_id']) for e in examples])
 thumbs=[]
 for e in examples:
  im=Image.open(OUT/e['file']).convert('RGB');im.thumbnail((960,410));thumbs.append(im.copy())
 if thumbs:
  contact=Image.new('RGB',(1920,410*((len(thumbs)+1)//2)),(245,248,250))
  for i,im in enumerate(thumbs):contact.paste(im,((i%2)*960,(i//2)*410))
  contact.save(OUT/'examples_contact.png')
 def counttable(counter,labelmap,den):
  x='<table><tr><th>အမျိုးအစား</th><th>Seed သုံးခု စုစုပေါင်း</th><th>Seed ပျမ်းမျှ</th><th>သက်ဆိုင်ရာ cohort %</th></tr>'
  for k,v in counter.most_common():x+=f'<tr><td>{labelmap.get(k,(k,k))[1]}</td><td>{v:,}</td><td>{v/3:,.1f}</td><td>{100*v/den:.1f}%</td></tr>'
  return x+'</table>'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Epoch4 FN stage audit</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#243d4b;margin:0}main{max-width:1180px;margin:auto;padding:32px;background:white}h2{margin-top:35px}.box{padding:20px;background:#e8f4f0;border-left:5px solid #178e87}.warn{background:#fff4e5;border-color:#c89550}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d9e4e9;text-align:left}th{background:#eef4f7}img{width:100%}pre{padding:18px;background:#f2f6f8;line-height:1.8;overflow:auto}a{color:#087d83}</style><main><p>2026-12-12 · V61 · Nonmutating epoch4 audit</p><h1>Detection box ရှိပြီးသား FN ကို ဘယ်အဆင့်က ပယ်သလဲ?</h1>
<div class="box"><b>အဓိကအဖြေ — MLP score rejection တစ်ခုတည်းက အဓိက မဟုတ်ပါ။</b><p>Clean useful box ရှိသော FN အများစုတွင် မှန်ကန်သော confirmed source ကို GT ownership rule ဖြင့် အတည်မပြုနိုင်ခြင်း၊ low-score activation / confirmation စည်းကမ်းနှင့် candidate eligibility တို့က အရေးကြီးသည်။ “No verified source” သည် track လုံးဝမရှိကြောင်း သက်သေ မဟုတ်ပါ။</p></div>
<h2>၁။ FN အားလုံးကို ခွဲကြည့်ခြင်း</h2><p>Seed သုံးခု၏ FN စုစုပေါင်း 8,159 person-frames ဖြစ်ပြီး seed ပျမ်းမျှ 2,719.7 ဖြစ်သည်။ Scene 09/13 စုစုပေါင်း 636 frames ကို seed တစ်ခုစီ စမ်းထားသည်။ ဤကိန်းများသည် independent လူအရေအတွက် မဟုတ်ပါ။</p>
<table><tr><th>FN cohort</th><th>စုစုပေါင်း</th><th>Seed ပျမ်းမျှ</th></tr>'''
 for k,l in zip(covkeys,['Ordinary box နှင့် GT IoU ≥0.5 မရှိ','Geometric box ရှိသော်လည်း crop/owner မသေချာ','Clean useful ordinary box ရှိ']):h+=f'<tr><td>{l}</td><td>{coverage[k]:,}</td><td>{coverage[k]/3:,.1f}</td></tr>'
 h+='</table><img src="FN_overview.png" alt="Coverage and source-qualified FN stages"><p>Ordinary detections သည် score ≥0.10 ဖြစ်သည်။ Geometric support သည် GT IoU ≥0.5 တစ်ခုခု ရှိခြင်းသာ ဖြစ်သည်။ Clean useful support တွင် marked person owner တစ်ဦးတည်းဖြစ်ခြင်း၊ ignored GT overlap မရှိခြင်းနှင့် substantial mixed-person crop မဖြစ်ခြင်းကို ထပ်လိုသည်။ Ambiguous boxes များအားလုံး အသုံးမဝင်ဟု မဆိုလိုပါ—clean cohort သည် conservative subset ဖြစ်သည်။</p>'
 h+='<h2>၂။ Clean useful box ရှိသော 1,834 FN cases: source-qualified attribution</h2><div class="scroll">'+counttable(primary,LABELS,len(clean))+'</div><p>Verified confirmed source ဆိုသည်မှာ အရင် observations နှစ်ခုနှင့် latest gallery box တို့ကို clean GT owner တူကြောင်း စစ်နိုင်သော track ဖြစ်သည်။ ဒီစည်းကမ်းကို ဖြတ်သော live confirmed source ရှိသည်မှာ <b>'+str(summary['verified_confirmed_source_cases'])+'</b> cases ဖြစ်သည်။ ကျန် cases များတွင် source မရှိခြင်း၊ tentative ဖြစ်ခြင်း သို့မဟုတ် ownership မသေချာခြင်းတို့ ပါဝင်နိုင်သည်။</p>'
 h+='<p>Primary category ကို case တစ်ခုစီ၏ အထောက်အထားအရှိဆုံး၊ pipeline ထဲ အဝေးဆုံးရောက်သော source-preserving route ဖြင့် တစ်မျိုးသာ ရွေးထားသည်။ အခြား route tags ကို raw cases ထဲတွင် ထိန်းထားသည်။ ဒါသည် sole cause သို့မဟုတ် rule ပြင်လျှင် ပြန်ရမည့် FN အရေအတွက် မဟုတ်ပါ။</p><h3>Verified confirmed source ရှိသော 126 cases သီးခြားကြည့်ခြင်း</h3><div class="scroll">'+counttable(verified,LABELS,126)+'</div><p>ဒီအုပ်စုတွင် 69 cases က IoU gate၊ 25 cases က gap scope၊ 26 cases က earlier-stage / assignment competition နှင့် 6 cases က learned nonpositive score ဖြစ်သည်။ ဒီရာခိုင်နှုန်းများသည် FN အားလုံး၏ ရာခိုင်နှုန်း မဟုတ်ပါ။</p>'
 h+='<h2>၃။ Box ကိုယ်တိုင် ဘယ်လိုအဆုံးသတ်သလဲ?</h2><div class="scroll">'+counttable(dispositions,BOX_LABELS,len(clean))+'</div><img src="box_dispositions.png" alt="Actual candidate disposition"><div class="box warn"><b>IoU gate ကို အကုန်လျှော့ရမည်ဟု မကောက်ပါနှင့်။</b><p>ဒီ detector-centric view သည် အမှန်တကယ်ရှိသော eligible rows အားလုံးကို စစ်သည်။ ထို rows က မှန်သောလူ၏ source ဖြစ်ကြောင်း မသေချာပါ။ Eligible rows အားလုံး gate မဖြတ်ခြင်းသည် correct source track မရှိခြင်း / scope အပြင်ရောက်ခြင်းနှင့်လည်း ဆက်စပ်နိုင်သည်။ Source-qualified view နှင့် ဒီ view သည် cohort တစ်ခုတည်းကို မတူသောမေးခွန်းနှစ်ခုဖြင့် ခွဲထားခြင်းဖြစ်၍ ကိန်းများကို ထပ်ပေါင်းမတွက်ပါနှင့်။</p></div>'
 h+='<h2>၄။ Low-score activation ကို ထပ်စစ်ခြင်း</h2><p>Low-score / no-verified-source cases '+str(activation['low_score_no_verified_source_cases'])+' ထဲမှ <b>'+str(activation['among_these_never_had_geometric_high_detection'])+'</b> cases တွင် analysis window အစမှ ယခု frame အထိ GT IoU ≥0.5 နှင့် score ≥0.60 ရှိသော detection တစ်ခုမှ မတွေ့ပါ။ ဒါက window-local evidence ဖြစ်ပြီး video တစ်ခုလုံးမှာ တစ်ခါမှ မရှိဟု မဆိုလိုပါ။ Geometric high box ရှိခဲ့ခြင်းကလည်း clean source တည်ဆောက်ခဲ့ကြောင်း မသက်သေပြပါ။</p>'
 h+='''<h2>၅။ Code rules ကို လွယ်လွယ်ရှင်းခြင်း</h2><pre>score ≥0.60 → high stage / tentative confirmation / new birth
0.10≤score&lt;0.60 → confirmed tracks only
  gap0: normal low-score matching
  gap1–4: recovery
  gap&gt;4: low-score recovery pool မဝင်

Confirmed source → high IoU gate0.30 / low-recovery IoU gate0.50
  gate ဖြတ်မှ candidate + no-match scoring
  learned reward = appearance prior + pair MLP − no-match MLP
  reward&gt;0 ဖြစ်သော edges ကို Hungarian / unmatched dummies ဖြင့် ရွေး

Tentative track → next high-score confirmation လို
Confirmed track → retention limitကျော်လျှင် expiry</pre>'''
 h+='<h2>၆။ လက်တွေ့ cases — GT / detection / matching prediction</h2>'
 for e in examples:h+=f'<h3>{html.escape(LABELS[e["category"]][1])}</h3><img src="{e["file"]}" alt="{html.escape(e["category"])}"><p>Illustrative observed case ဖြစ်သည်။ Policy ပြောင်းထားသော before/after result မဟုတ်ပါ။ GT သည် offline annotation အတွက်သာ ဖြစ်သည်။</p>'
 h+='<h2>၇။ ဒီရလဒ်အပေါ် ဘာကို ဦးစားပေးသင့်သလဲ?</h2><ol><li><b>Track activation / confirmation အတွက် controlled test ကို အရင်စဉ်းစားပါ။</b> Low-score detections မှ ချက်ချင်း output / birth ပေးခြင်းက အရင် tests တွင် FP/IDSW ပြဿနာရှိခဲ့သည်။ ယခု audit ကိုအခြေခံ၍ temporal-consistent pending tracklets / confirmation ကို သီးခြား စမ်းနိုင်သော်လည်း improvement အာမမခံပါ။</li><li><b>Verified source ရှိသော gate / scope cases ကို သီးခြားပြင်စမ်းပါ။</b> Gate ကို အကုန်ချဲ့ခြင်းအစား candidate exclusion နှင့် gap eligibility ကို controlled ablation လုပ်ပြီး per-seed IDSW constraint ထားသင့်သည်။</li><li><b>MLP training ကို အမှန်တကယ် score reject လုပ်ထားသော positive routes နှင့် rivalry cases ပေါ် အခြေခံပါ။</b> ယခု evaluation frames ကို training ထဲ မထည့်ပါနှင့်။ Analogous cases ကို training split မှ စုပါ။ Scoring head သည် candidate pool မဝင်သော pair ကို ရွေး၍ မရပါ။</li></ol>'
 h+='<div class="box warn">ဒီ audit သည် policy ပြောင်းပြီး FN လျော့ကြောင်း သက်သေပြထားခြင်း မဟုတ်ပါ။ Exact baseline replay၊ matching trace နှင့် GT operational labels ဖြင့် လက်ရှိ local barriers ကို ရှင်းထားခြင်းဖြစ်သည်။ Unknown identity များကို မှားသော match ဟု အတင်းမသတ်မှတ်ထားပါ။ Reused development data ဖြစ်၍ independent confirmation မရှိသေးပါ။</div>'
 h+='<h2>၈။ Verification နှင့် raw evidence</h2><p>GT native format XYWH ကို audit XYXY သို့ ပြောင်းထားပြီး frame 1,908 ခုလုံးတွင် native evaluator IoU နှင့် ကိုက်ညီကြောင်း စစ်ထားသည်။ Instrumented tracker သည် original tracker နှင့် archived epoch4 output ကို seed / scene ခြောက်ခုလုံး byte-exact ပြန်ထုတ်သည်။ Model weights မပြောင်းပါ။ GT labels သည် frame update ပြီးမှ analysis အတွက်သာ သုံးသည်။ Initial coordinate interpretation error ကို စစ်ဆေးတွေ့ရှိပြီး invalid diagnostic outputs ကို quarantine လုပ်ထားသည်။ ဤ report သည် corrected audit သာ အသုံးပြုသည်။</p><ul><li><a href="summary.json">Summary</a> · <a href="stage_counts.csv">Stage counts</a> · <a href="FN_cases.csv">Every FN index</a> · <a href="cases.jsonl.gz">Full case routes (gzip JSONL)</a></li><li><a href="activation_history.csv">Activation history</a> · <a href="activation_summary.json">Activation summary</a> · <a href="examples.json">Example metadata</a></li><li><a href="replay_checks.json">Exact baseline replay</a> · <a href="reference_checks.json">Native GT/IoU checks</a> · <a href="coordinate_correction.json">Coordinate correction record</a> · <a href="plan.json">Locked audit plan</a></li></ul></main></html>'
 (OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2));print('REPORT COMPLETE')
if __name__=='__main__':main()
