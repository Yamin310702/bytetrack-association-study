"""Korean research charts from audited full-scene COCO-detector comparisons."""
import csv,hashlib,json,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';OUT.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker
font_manager.fontManager.addfont('/System/Library/Fonts/AppleSDGothicNeo.ttc')
fontname=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams.update({'font.family':fontname,'axes.unicode_minus':False,'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#C9D5DF','text.color':'#203248','axes.labelcolor':'#203248','xtick.color':'#536578','ytick.color':'#203248','figure.facecolor':'#F6F8FC','axes.facecolor':'#F6F8FC'})
def read(p):return list(csv.DictReader(p.open()))
sources={
 'gate':ROOT/'professor_aligned_study/results/combined_metrics.csv',
 'noise':ROOT/'persistent_birth_study/results/previous_methods_combined_corrected.csv',
 'priority':ROOT/'confirmed_priority_study/results/combined_metrics.csv',
 'color':ROOT/'appearance_study/results/combined_metrics.csv',
 'floors':ROOT/'professor_remaining_study/results/all_six_comparison/combined_metrics.csv'}
raw={k:read(p) for k,p in sources.items()}
# Stable plot order; each label describes the actual tested configuration.
models=[
 ('fixed010','IoU만 사용 · 고정 0.10','gate','iou010','#8696A7'),
 ('adaptive','최근 기록 기반 adaptive','gate','iou_adaptive','#4B78A4'),
 ('context','최근 기록 + 매칭 모호성','floors','context_adaptive','#699CB3'),
 ('maha','IoU + Mahalanobis gate','gate','mahalanobis010','#8274AD'),
 ('gap1','Adaptive + Gap-1 recovery','noise','recover_gap1','#DF9A42'),
 ('scoreR','Gap-1 + score-scaled R','noise','score_scaled_R','#C17B4F'),
 ('births','Low-score births · 3회 확인','priority','persistent3','#CA6A79'),
 ('priority','Births + confirmed 우선','priority','full_priority3','#409B90'),
 ('color','Births + 우선순위 + 색상','color','appearance025','#167C73')]
keys=['FP','FN','IDSW','Frag','IDF1','HOTA'];titles={'FP':'FP · 잘못 검출한 관측','FN':'FN · 놓친 관측','IDSW':'IDSW · ID 변경','Frag':'Frag · 추적 끊김','IDF1':'IDF1 · ID 일관성','HOTA':'HOTA · 종합 추적 성능'}
records=[]
for benchmark in ['MOT17','MOT20']:
 for name,label,src,variant,color in models:
  matches=[r for r in raw[src] if r['benchmark']==benchmark and r['variant']==variant and r['sequence']=='COMBINED_SEQ'];assert len(matches)==1,(benchmark,name)
  r=matches[0];row=dict(dataset=benchmark,method=name,label_ko=label,source_variant=variant,source=str(sources[src]),color=color)
  for k in keys:row[k]=float(r[k]) if k in ['IDF1','HOTA'] else int(r[k])
  row.update({k:int(r[k]) for k in ['IDTP','IDFP','IDFN']})
  assert abs(row['IDF1']-200*row['IDTP']/(2*row['IDTP']+row['IDFP']+row['IDFN']))<1e-8
  records.append(row)
lookup={(r['dataset'],r['method']):r for r in records}
pairs=[('adaptive','fixed010','최근 기록 기반 adaptive'),('context','adaptive','매칭 모호성 추가'),('maha','fixed010','Mahalanobis gate 추가'),('gap1','adaptive','Gap-1 recovery 추가'),('scoreR','gap1','Score-scaled R 추가'),('births','gap1','Low-score births 추가'),('priority','births','Confirmed 우선순위 추가'),('color','priority','색상 정보 추가')]
deltas=[]
for dataset in ['MOT17','MOT20']:
 for new,old,label in pairs:
  a,b=lookup[dataset,old],lookup[dataset,new]
  deltas.append(dict(dataset=dataset,method=new,reference=old,label_ko=label,reference_label_ko=a['label_ko'],**{k:b[k]-a[k] for k in keys}))
thresholds=[]
for dataset in ['MOT17','MOT20']:
 for name,floor in [('fixed008',.08),('fixed010',.10),('fixed012',.12),('fixed0125',.125),('fixed013',.13),('fixed015',.15)]:
  r=next(r for r in raw['floors'] if r['benchmark']==dataset and r['variant']==name and r['sequence']=='COMBINED_SEQ')
  thresholds.append(dict(dataset=dataset,threshold=floor,method=name,**{k:float(r[k]) if k in ['IDF1','HOTA'] else int(r[k]) for k in keys}))
for r in records:
 if r['method']=='fixed010':
  q=next(q for q in thresholds if q['dataset']==r['dataset'] and q['threshold']==.1)
  for k in keys:assert abs(q[k]-r[k])<1e-8

def write(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write('technique_metrics.csv',records);write('paired_differences.csv',deltas);write('threshold_metrics.csv',thresholds)
FOOT='동일한 COCO 사전학습 검출기 · MOT17 5,316프레임 / MOT20 8,931프레임 · 이전에 확인한 개발 데이터\n공식 ByteTrack 성능 및 최근 MOT 검출기 실험과 별도입니다. 막대 길이는 0부터 시작합니다.'
files=[]
for index,key in enumerate(['HOTA','IDF1','FP','FN','IDSW','Frag'],1):
 fig,axes=plt.subplots(1,2,figsize=(16,8.4));fig.subplots_adjust(left=.20,right=.95,top=.82,bottom=.14,wspace=.55)
 for ax,dataset in zip(axes,['MOT17','MOT20']):
  rr=[lookup[dataset,q[0]] for q in models];values=[q[key] for q in rr];yy=np.arange(len(rr))
  ax.barh(yy,values,height=.64,color=[q['color'] for q in rr]);ax.set_yticks(yy,[q['label_ko'] for q in rr],fontsize=11);ax.invert_yaxis()
  maximum=max(values);ax.set_xlim(0,maximum*1.24);ax.set_title(dataset,fontsize=17,pad=14,weight='bold');ax.xaxis.grid(True,alpha=.12);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,pad=9)
  if key in ['HOTA','IDF1']:ax.set_xlabel('점수 (%) · 높을수록 좋음 ↑')
  else:
   ax.set_xlabel('횟수 · 낮을수록 좋음 ↓')
   ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4,integer=True))
   ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_:f'{v:,.0f}'))
  for y,value in enumerate(values):ax.text(value+maximum*.018,y,f'{value:.3f}' if key in ['HOTA','IDF1'] else f'{value:,}',va='center',fontsize=11)
 fig.suptitle(titles[key]+' 비교',fontsize=24,weight='bold',y=.965)
 fig.text(.5,.89,'방법 9개 · 두 데이터셋은 각 패널 안에서 비교하세요',ha='center',fontsize=13,color='#63748A')
 fig.text(.5,.035,FOOT,ha='center',fontsize=10,color='#63748A',linespacing=1.5)
 file=f'{index:02d}_{key}_comparison_ko.png';fig.savefig(OUT/file,dpi=170);plt.close(fig);files.append(file)
# Explicit before/after effects: every row names its own unchanged comparator.
fig,axes=plt.subplots(1,2,figsize=(18,9.4));fig.subplots_adjust(left=.28,right=.95,top=.83,bottom=.15,wspace=.8)
limit=max(abs(q['HOTA']) for q in deltas)*1.25
for ax,dataset in zip(axes,['MOT17','MOT20']):
 rr=[q for q in deltas if q['dataset']==dataset];values=[q['HOTA'] for q in rr];colors=['#168579' if v>1e-9 else '#C55B6F' if v< -1e-9 else '#8696A7' for v in values]
 ax.barh(range(len(rr)),values,color=colors,height=.62);ax.set_yticks(range(len(rr)),[q['label_ko']+'\n기준: '+q['reference_label_ko'] for q in rr],fontsize=10);ax.invert_yaxis();ax.axvline(0,color='#7A8B9E',lw=1);ax.set_xlim(-limit,limit);ax.set_title(dataset,fontsize=17,weight='bold');ax.set_xlabel('HOTA 변화 (percentage points)');ax.tick_params(axis='y',length=0,pad=10);ax.xaxis.grid(True,alpha=.12);ax.set_axisbelow(True)
 for y,v in enumerate(values):ax.text(v+(.05 if v>=0 else -.05),y,f'{v:+.3f}',ha='left' if v>=0 else 'right',va='center',fontsize=11)
fig.suptitle('각 기술을 추가했을 때 HOTA가 얼마나 바뀌었나요?',fontsize=23,weight='bold',y=.96)
fig.text(.5,.885,'초록: 개선  |  빨강: 악화  ·  각 행의 비교 기준이 다릅니다.',ha='center',fontsize=13)
fig.text(.5,.04,'조건부·순차적 비교입니다. 효과를 단순히 더할 수 없습니다. 개발 데이터 결과이며 통계적 유의성을 표시한 그림이 아닙니다.',ha='center',fontsize=11,color='#63748A')
file='07_paired_HOTA_effects_ko.png';fig.savefig(OUT/file,dpi=170);plt.close(fig);files.append(file)
# Threshold figure is a separate ablation, not mixed with mechanism rows.
fig,axes=plt.subplots(1,2,figsize=(13,6.5));fig.subplots_adjust(left=.08,right=.96,top=.78,bottom=.19,wspace=.25)
for ax,dataset in zip(axes,['MOT17','MOT20']):
 rr=[q for q in thresholds if q['dataset']==dataset];values=[q['HOTA'] for q in rr];pos=np.arange(6)
 ax.bar(pos,values,color='#4B78A4',width=.65);ax.set_xticks(pos,[f'{q["threshold"]:g}' for q in rr]);ax.set_ylim(0,max(values)*1.2);ax.set_title(dataset,fontsize=17,weight='bold');ax.set_xlabel('Low-score threshold');ax.set_ylabel('HOTA (%) ↑');ax.yaxis.grid(True,alpha=.12);ax.set_axisbelow(True)
 for y,value in enumerate(values):ax.text(y,value+max(values)*.03,f'{value:.3f}',ha='center',fontsize=11)
fig.suptitle('고정 threshold 6개 비교',fontsize=23,weight='bold',y=.96);fig.text(.5,.86,'같은 검출기와 tracker에서 low-score threshold만 변경했습니다.',ha='center',fontsize=13);fig.text(.5,.05,'HOTA가 가장 높은 threshold도 FP·FN·IDSW 전체에서 가장 좋은 설정을 뜻하지는 않습니다.',ha='center',fontsize=11,color='#63748A')
file='08_threshold_HOTA_ko.png';fig.savefig(OUT/file,dpi=170);plt.close(fig);files.append(file)
# Categorical effect matrix with exact deltas: colors encode direction, not magnitude.
fig,axes=plt.subplots(1,2,figsize=(20,10));fig.subplots_adjust(left=.2,right=.97,top=.82,bottom=.12,wspace=.45)
from matplotlib.colors import ListedColormap
for ax,dataset in zip(axes,['MOT17','MOT20']):
 rr=[q for q in deltas if q['dataset']==dataset];mat=np.zeros((len(rr),6))
 for i,q in enumerate(rr):
  for j,key in enumerate(keys):
   val=q[key] if key in ['IDF1','HOTA'] else -q[key];mat[i,j]=1 if val>1e-9 else -1 if val< -1e-9 else 0
 ax.imshow(mat,cmap=ListedColormap(['#F7D9DE','#E8EDF3','#D2EDE6']),vmin=-1,vmax=1,aspect='auto');ax.set_xticks(range(6),['FP ↓','FN ↓','IDSW ↓','Frag ↓','IDF1 ↑','HOTA ↑']);ax.set_yticks(range(8),[q['label_ko'] for q in rr],fontsize=11);ax.tick_params(length=0,pad=10);ax.set_title(dataset,fontsize=17,pad=18,weight='bold')
 for i,q in enumerate(rr):
  for j,key in enumerate(keys):
   value=q[key]
   label=(f'{value:+.6f}' if 0<abs(value)<.0005 else f'{value:+.3f}') if key in ['IDF1','HOTA'] else f'{value:+,}'
   ax.text(j,i,label,ha='center',va='center',fontsize=10)
fig.suptitle('한 가지 기술을 추가했을 때: 좋아진 지표와 나빠진 지표',fontsize=23,weight='bold',y=.96)
fig.text(.5,.88,'초록 = 개선 / 빨강 = 악화 / 회색 = 같음 · 숫자 = 실제 변화량 · 색 진하기는 크기를 뜻하지 않습니다.',ha='center',fontsize=13)
fig.text(.5,.035,'비교 기준: adaptive←고정 .10; 모호성←adaptive; Mahalanobis←고정 .10; Gap-1←adaptive; R·births←Gap-1; 우선순위←births; 색상←우선순위\nFP/FN/IDSW/Frag: 횟수 차이  |  IDF1/HOTA: percentage-point 차이  |  이전에 확인한 개발 데이터의 조건부 비교',ha='center',fontsize=11,color='#63748A',linespacing=1.6)
file='09_all_metric_effect_matrix_ko.png';fig.savefig(OUT/file,dpi=170);plt.close(fig);files.append(file)
payload=dict(records=records,deltas=deltas,thresholds=thresholds,models=[dict(name=q[0],label=q[1]) for q in models],pairs=[dict(name=q[0],reference=q[1],label=q[2]) for q in pairs],metricTitles=titles,files=files)
(OUT/'chart_data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
manifest=dict(scope='Early COCO-pretrained detector / custom tracker; MOT17 5316 frames and MOT20 8931 frames. All scenes inspected previously. Not the recent MOT-trained detector half-validation study or official ByteTrack.',source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.values()},audited_identity_formula_verified=True,baseline_fixed010_cross_source_verified=True,technique_records=len(records),paired_records=len(deltas),threshold_records=len(thresholds),zero_origin_absolute_bars=True,Korean_font=fontname,files=files)
(OUT/'checks.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print('Created',len(files),'Korean research figures and verified data tables.')
