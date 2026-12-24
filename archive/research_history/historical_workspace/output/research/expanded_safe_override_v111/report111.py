from pathlib import Path
import json,csv,base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'results';A=O/'figures';A.mkdir(exist_ok=True);D=H.parents[1]/'pdf';D.mkdir(exist_ok=True)
data=json.loads((O/'data_lock.json').read_text());old=json.loads((H.parent/'safe_override_v110/results/data_lock.json').read_text());summary=json.loads((O/'training_summary.json').read_text());analysis=json.loads((O/'analysis.json').read_text());audit=json.loads((O/'external_action_summary.json').read_text());ab={r['method']:r for r in audit};selection=json.loads((O/'selection.json').read_text());metrics=list(csv.DictReader((O/'tracking/external/combined_metrics.csv').open()));by={r['variant']:r for r in metrics};seeds=[20261201,20261202,20261203]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(11.5,2.4));rr=data['per_scene'];colors=['#b17b45' if r['scene'] in ['MOT17-02-FRCNN','MOT17-09-FRCNN','MOT17-10-FRCNN','MOT17-13-FRCNN'] else '#258e85' for r in rr];vals=[r['safe_override_queries'] for r in rr];ax.bar([r['scene'].split('-')[1] for r in rr],vals,color=colors)
for i,v in enumerate(vals):ax.text(i,v+.12,str(v),ha='center')
ax.set_ylim(0,max(1,max(vals))*1.3);ax.set_ylabel('Safe-override\nqueries (unique)',fontsize=10);ax.set_xlabel('MOT17 scene (one physical video each)');ax.set_title('New-to-head scenes: 02 / 09 / 10 / 13 (brown)');fig.tight_layout();fig.savefig(A/'positive_coverage.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,2.6));cols=['#258e85','#b95271','#4c7097']
for i,r in enumerate(summary):
 hist=list(csv.DictReader((O/f'histories/s{r["seed"]}_full.csv').open()));axs[0].plot([int(z['epoch']) for z in hist],[float(z['total']) for z in hist],color=cols[i],label=f'Seed{i+1}: {r["selected_epoch"]}epochs');axs[1].plot(range(1,61),r['pooled_OOF_objective'],color=cols[i],label=f'Seed{i+1}');e=r['selected_epoch'];axs[1].plot(e,r['pooled_OOF_objective'][e-1],'o',color=cols[i])
for ax,title in zip(axs,['Full-refit training loss','Held-scene new-head loss (7 folds)']):ax.set_title(title);ax.set_xlabel('Epoch');ax.set_ylabel('Loss');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(A/'losses.png',dpi=180);plt.close(fig)
# Deterministic TRAINING example illustrations; no development outcome selects them.
import pickle
from PIL import Image
views=pickle.load((O/'examples.pkl').open('rb'));identities=pickle.load((O/'identity_examples.pkl').open('rb'));identity={r['case']:r for r in identities};newscenes=['MOT17-02-FRCNN','MOT17-09-FRCNN','MOT17-10-FRCNN','MOT17-13-FRCNN'];chosen=[]
for seq in newscenes:
 for r in views:
  js=np.flatnonzero(r['eligible']&(r['labels']==1))
  if r['scene']==seq and len(js):chosen.append((r,int(js[0]),'Safe positive'));break
 if len(chosen)>=2:break
negative=None
for r in views:
 if r['scene'] not in newscenes:continue
 js=[j for j in range(len(r['labels'])) if r['eligible'][j] and r['identity_reasons'][j]=='different_person' and r['weights'][j]==2 and not r['future_preservation_risks'][j]]
 if js:negative=(r,js[0],'Different-person hard negative');break
if negative:chosen.append(negative)
root=Path(json.loads((O/'plan.json').read_text())['training_GT_root']);gtmemo={};cachememo={}
def own(box,rows):
 b=rows[:,2:6].copy();b[:,2:]+=b[:,:2];wh=np.maximum(np.minimum(box[2:],b[:,2:])-np.maximum(box[:2],b[:,:2]),0);inter=wh.prod(1);area=np.maximum(box[2:]-box[:2],0).prod();ar=np.maximum(b[:,2:]-b[:,:2],0).prod(1);ov=inter/np.maximum(area+ar-inter,1e-12);good=np.flatnonzero((ov>=.5)&(rows[:,6]!=0)&(rows[:,7]==1));return int(rows[good[0],1]) if len(good)==1 else '?'
if chosen:
 fig,axs=plt.subplots(2,len(chosen),figsize=(11,3.6),squeeze=False)
 for col,(r,j,label) in enumerate(chosen):
  seq=r['scene']
  if seq not in cachememo:
   with np.load(O/'cache'/f'{seq}.npz') as z:cachememo[seq]=(z['offsets'].copy(),z['boxes'].copy())
   gtmemo[seq]=np.loadtxt(root/seq/'gt/gt.txt',delimiter=',',ndmin=2)
  off,bb=cachememo[seq];gt=gtmemo[seq];refs=[r['source_refs'][j][-1],r['new_refs'][-1]]
  for row,(f,k) in enumerate(refs):
   b=bb[off[f-1]+k,:4];im=Image.open(root/seq/'img1'/f'{f:06d}.jpg');w,h=b[2:]-b[:2];region=(max(0,int(b[0]-.2*w)),max(0,int(b[1]-.05*h)),min(im.width,int(b[2]+.2*w)),min(im.height,int(b[3]+.05*h)));ax=axs[row,col];ax.imshow(im.crop(region));ax.axis('off');ax.set_title(f'{label}\nScene{seq.split("-")[1]}, {"source" if row==0 else "current"}, f{f}, GT{own(b,gt[gt[:,0]==f])}',fontsize=9)
 fig.tight_layout();fig.savefig(A/'new_training_examples.png',dpi=180);plt.close(fig)
def img(n):return '<img src="data:image/png;base64,'+base64.b64encode((A/n).read_bytes()).decode()+'">'
def table(head,rows):return '<table><thead><tr>'+''.join('<th>'+str(v)+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in rr)+'</tr>' for rr in rows)+'</tbody></table>'
def page(n,title,body):return f'<section><header>V111 · V110 DATA-ONLY RETRAINING / FIXED V95 + V108 BASE</header><article><h1>{title}</h1>{body}</article><footer>All 7 MOT17 physical scenes are TRAIN · reused DanceTrack0023/24/27 development · no 0016/0020 training or tuning<span>{n} / 5</span></footer></section>'
C=[];n=data['counts'];o=old['counts'];neg=json.loads((O/'unique_negative_coverage.json').read_text())
C.append(page(1,'학습 장면을 3개에서 7개로 늘리고 실제 override 예제를 추가했습니다.',table(['Training coverage','V110','Expanded V111'],[['Physical MOT17 scenes',3,7],['Unique frames','2,787','5,316'],['Natural confirmation queries',o['unique_confirmation_queries'],n['confirmation_queries']],['Unique safe-override positive queries',3,n['safe_override_unique_queries']],['Negative override views (not independent people)',o['known_negative_override_pairs'],n['negative_override_views']],['Unique different-person negative keys',neg['old']['known_different_person_keys'],neg['expanded']['known_different_person_keys']],['Deduplicated feature/alias-state views',436,n['deduplicated_view_rows']]])+img('positive_coverage.png')+'''<p>새로 head training에 포함한 장면은 02/09/10/13, 총 2,529 frames입니다. 같은 video의 DPM/SDP/FRCNN copies를 세 번 세지 않았습니다. 기존 V110의 436개 view는 features, labels, provenance까지 그대로 보존했습니다.</p><p class="mm">Training data ကို ပိုထည့်ပြီး architecture နဲ့ loss ကို မပြောင်းဘဲ ပြန်လေ့ကျင့်တာပါ။ အသစ်ထည့်တဲ့ scenes တွေက အရင် development မှာ ကြည့်ဖူးပြီးသားဖြစ်လို့ independent validation မဟုတ်ပါ။</p>'''))
C.append(page(2,'새 예제는 training GT로 확인했고, unknown은 별도로 남겼습니다.',img('new_training_examples.png')+'''<p>위 사진은 새 training scenes에서 순서대로 고른 positive 두 사례와 different-person hard negative의 예시입니다. 위쪽은 source memory, 아래쪽은 current detection입니다. 그림을 고르는 데 development 결과나 모델 seed의 성능은 쓰지 않았습니다. 새 confirmed different-person boundary hard negative는 scene10/frame29의16→4로, unique case는 1개뿐입니다. 나머지 preservation-intent negatives와 구분했습니다.</p><p>기존과 같은 보수적인 label 기준을 사용했습니다. Current high observations 두 개와 source high-memory 두 개의 GT가 같고, 알려진 source-history 충돌이 없으며, source가 birth 이전 마지막 native prior ID와 같아야 positive입니다.</p><p>미래의 GT-verified correct V95 action에 필요한 ID를 예약할 위험은 별도의 preservation-intent negative입니다. 이 label은 training용 정책 의도이며, 서로 다른 사람이라는 GT나 실제 피해가 반드시 발생한다는 증거가 아닙니다.</p><p class="mm">လူမှန် examples နဲ့ လူမှား hard negatives ကို GT နဲ့ စစ်ထားပါတယ်။ မသေချာတဲ့ identity ကို အတင်း လူမှား label မပေးပါ။ Future information ကို training label အတွက်ပဲ သုံးပြီး runtime inputs ထဲ မထည့်ပါ။</p>'''))
C.append(page(3,'706-parameter V110 구조와 loss를 그대로 유지해 다시 학습했습니다.',img('losses.png')+table(['Component / control','Unchanged setting'],[['Candidate / no-match heads','44 → 12 ReLU → 1 and 17 → 8 ReLU → 1; 706 parameters'],['Loss','Override CE + action BCE + auxiliary BCE + pair ranking; same hard-negative / preservation weights'],['Optimizer / budget','AdamW lr0.003, weight decay0.0001, clip5; 60-epoch budget'],['OOF / normalization','7 scene folds × 3 seeds; normalization only from fitting scenes'],['Selected full-refit epochs',' / '.join(str(r['selected_epoch']) for r in summary)]])+'''<p>새 neural seeds는 verifier만 바꿉니다. V95와 V108 base는 이전에 고정한 seed3을 유지했습니다. YOLO/OSNet/V82 motion/Kalman과 V95/V108 weights는 업데이트하지 않았습니다. 새로운 데이터의 효과를 보기 위한 비교입니다.</p><p class="mm">Head အသစ်ကို backpropagation နဲ့ ပြန်လေ့ကျင့်ပါတယ်။ Detector နဲ့ V95/V108 ကို မပြောင်းပါ။ Model loss လျော့တာနဲ့ tracking တိုးတက်တာကို သီးခြားစစ်ထားပါတယ်။</p>'''))
rawrows=[]
for name,label in [('V95','Fixed V95'),('V108','Fixed V108')]+[(f'raw_s{s}',f'V111 raw seed{i+1}') for i,s in enumerate(seeds)]:
 r=by[name];rawrows.append([label,int(r['IDSW']),int(r['FN']),f'{float(r["IDF1"]):.3f}',f'{float(r["HOTA"]):.3f}'])
selectedrows=[]
for i,s in enumerate(seeds):
 r=by[f'selected_s{s}'];selectedrows.append([i+1,'ON, bias '+str(selection[str(s)]['bias']) if selection[str(s)]['enabled'] else 'OFF: V95 fallback',int(r['IDSW']),f'{float(r["IDF1"]):.3f}'])
passes=[r for r in analysis['combined'] if r['kind']=='selected' and r['training_selected']['enabled'] and r['combined_pass_both'] and r['every_scene_no_regression_both']]
verdict='이번 reused-development 비교에서 모든 scene 조건을 만족한 selected candidate가 있습니다. 아래 GT audit와 독립 검증의 한계를 함께 보고해야 합니다.' if passes else '이번 reused-development 비교에서 모든 scene 조건을 만족하는 안전한 selected improvement는 확인하지 못했습니다. Raw 결과로 threshold나 seed를 다시 고르지 않습니다.'
C.append(page(4,'사전에 고정한 설정으로 V95와 V108 모두와 비교했습니다.',table(['Raw diagnostic (bias 0)','IDSW ↓','FN ↓','IDF1 ↑','HOTA ↑'],rawrows)+table(['New verifier seed','Training-only selection','Selected IDSW','Selected IDF1'],selectedrows)+'<div class="call">'+verdict+'</div>'+'''<p>Selection은 training OOF에서만 했습니다. 모든 scene에서 두 reference 대비 FN/IDSW가 늘지 않고 IDF1이 낮아지지 않아야 하며, combined IDSW는 둘보다 낮아야 합니다. Correct action union 보존과 known wrong-person 조건도 유지했습니다.</p><p class="mm">Comparison ရလဒ်ကိုကြည့်ပြီး seed၊ threshold သို့မဟုတ် epoch ပြန်မရွေးပါ။ OFF fallback က model အသစ်ရဲ့ improvement မဟုတ်ပါ။ ဒီ scenes တွေကို အရင်ကြည့်ဖူးလို့ independent test လို့ မတင်ပြပါ။</p>'''))
rr=[]
for i,s in enumerate(seeds):
 r=ab[f'raw_s{s}'];rr.append([i+1,str(r['V108_correct_actions_retained'])+'/'+str(r['V108_correct_reference']),r['semantics'].get('known_different_person',0),'accepted' if r['wrong819_present'] else 'not accepted','accepted' if r['ambiguous141_present'] else 'not accepted','retained' if r['correct1392_present'] else 'not retained'])
C.append(page(5,'GT action audit를 보고 지표 개선과 사람 구분 개선을 구분했습니다.',table(['Raw seed','V108 correct retained','Known wrong-person links','Wrong819: 86→77','Ambiguous141: 12→11','Correct1392: 125→121'],rr)+'''<p>세 raw model의 비교 prediction arrays는 V108과 정확히 같았습니다. Scene10/frame29의 training OOF wrong link는 세 모델이 모두 veto했지만, DanceTrack의 기존 두 실패는 남았습니다. 각 raw model의 actual re-link decisions를 GT와 다시 비교했습니다. Unknown crop ownership은 unknown으로 남겼습니다. 기존 실패가 사라졌다는 사실만으로 전체 시스템이 안전해졌다고 보지 않고, 새 wrong-person links와 correct-action 보존, fullsequence IDSW/FN/IDF1을 함께 확인했습니다.</p><h2>교수님께 드릴 설명</h2><p>“지난 실험에서는 실제 safe-override positive가 세 query뿐이었습니다. 그래서 이번에는 네 개의 MOT17 장면을 training에 추가하고, 기존 예제를 그대로 유지한 채 같은 verifier를 다시 학습했습니다. Architecture와 loss는 바꾸지 않았고, 새로운 positive와 hard negative의 효과를 보려고 했습니다. 실제 safe positive는 세 query에서 여덟 query로 늘었고, training OOF의 wrong link 한 사례는 거절했습니다. 하지만 비교 장면에서 세 seed 모두 V108과 같은 결과여서, 추가 ID switch 감소는 없었습니다. 모델 선택은 training scene folds에서만 했으며, V95와 V108 모두에 대한 안전 조건은 그대로 유지했습니다. 사용한 비교 scenes는 이미 본 development data이므로 독립 검증 결과라고 하지는 않겠습니다.”</p><p class="mm">Data ကို 5,316 frames အထိ တိုးပြီး positive query 8 ခုနဲ့ retrain လုပ်ခဲ့ပါတယ်။ ဒါပေမယ့် raw models သုံးခုလုံး V108 နဲ့ output တူနေတဲ့အတွက် ထပ်တိုး improvement မရသေးပါ။ Data တိုးလာတာနဲ့ tracking တိုးတက်တာကို သီးခြားတင်ပြသင့်ပါတယ်။</p><p class="small">Same V110 model/features/loss/optimizer reused. Existing436views retained exactly; no copied physical-video triplicates. New-head OOF only, not independent full-pipeline validation. All7MOT17scenes nowTRAIN; DanceTrack0023/24/27 remain reused development. No0016/0020images, GT or tuning.</p>'''))
css='''@page{size:A4 landscape;margin:0}*{box-sizing:border-box}body{margin:0;color:#183244;font:16px "Apple SD Gothic Neo",Arial,sans-serif}section{width:297mm;height:210mm;padding:30px 48px;position:relative;page-break-after:always;background:#fafcfd}section:last-child{page-break-after:auto}header{font-size:12px;letter-spacing:1px;color:#238b82}h1{font-size:25px;margin:12px 0 16px}h2{font-size:20px;margin:14px 0 8px}p{line-height:1.5;margin:12px 0}.mm{font-family:"Myanmar MN","Myanmar Sangam MN",sans-serif;font-size:15px;line-height:1.65}img{max-width:100%;display:block;margin:10px auto;height:175px}table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0}th{text-align:left;background:#214b65;color:white;padding:8px}td{padding:7px 8px;border-bottom:1px solid #dbe5ea}tr:nth-child(even){background:#edf3f5}.call{padding:12px 18px;background:#e1f1ed;border-left:5px solid #238b82;line-height:1.5;margin:14px 0}.small{font-size:12px;color:#486575}footer{position:absolute;bottom:25px;left:48px;right:48px;border-top:1px solid #d6e1e7;padding-top:9px;font-size:11px;color:#57707e}footer span{float:right}section:nth-child(2) img{height:270px}section:nth-child(3) img{height:180px}section:nth-child(5) table{table-layout:fixed}section:nth-child(5) th,section:nth-child(5) td{text-align:center;font-size:13px}'''
f=D/'V111_Expanded_Training_Safe_Override_Korean_Burmese.html';f.write_text('<!doctype html><meta charset="utf-8"><title>V111 Expanded Training Safe Override</title><style>'+css+'</style>'+''.join(C));print(f)
