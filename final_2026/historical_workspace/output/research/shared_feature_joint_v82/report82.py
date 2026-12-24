from pathlib import Path
import json,csv,numpy as np,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/v82_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results';read=lambda p:list(csv.DictReader(p.open()));p=json.loads((R/'plan.json').read_text());summaries={a:json.loads((R/'models'/a/'summary.json').read_text()) for a in p['arms']};curves={a:read(R/'models'/a/'epochs.csv') for a in p['arms']};rows=read(R/'tracking/validation/combined_metrics.csv');rr={r['variant'].split('_s')[0]:r for r in rows};order=['V71','frozen_motion','joint_detector','joint_motion'];cols=['#708a9e','#d0a15a','#7f75a4','#16857c']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(11.5,3.5),layout='constrained')
for a,col in [('frozen_motion',cols[1]),('joint_motion',cols[3])]:
 for ax,key,title in zip(axes,['validation_detection','motion_endpoint_RMSE'],['Validation detection loss (per image)','Validation motion endpoint RMSE (box WH units)']):ax.plot([int(r['epoch']) for r in curves[a]],[float(r[key]) for r in curves[a]],'-o',label=a,color=col,lw=2);ax.set(xlabel='Epoch',title=title,xticks=[0,1,2]);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
fig.suptitle('Fixed 2-epoch budget; final checkpoint only; one predeclared seed',fontsize=14);fig.savefig(R/'learning_curves.png',dpi=190);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,3.4),layout='constrained');keys=['9','15','18','21','22','motion_head'];values=[summaries['joint_motion']['motion_only_gradient'][k] for k in keys];pos=np.array(values);bars=ax.bar(np.arange(6),pos,color=['#16857c','#16857c','#c4ced5','#c4ced5','#c4ced5','#c88b52']);ax.bar_label(bars,labels=[f'{v:.2e}' if v>0 else '0 (expected)' for v in values],padding=4,fontsize=9);ax.set(xticks=np.arange(6),xticklabels=['Backbone 9','P3 neck 15','P4 neck 18','P5 neck 21','Detect head 22','Motion head'],ylabel='Gradient L2 norm',title='Motion loss ALONE reaches shared YOLO backbone + P3 neck');ax.set_ylim(0,max(values)*1.25);fig.savefig(R/'motion_gradient_proof.png',dpi=190);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12,6.1),layout='constrained')
for ax,key in zip(axes.flat,['FN','FP','IDSW','Frag','IDF1','HOTA']):
 vals=[float(rr[a][key]) for a in order];bars=ax.bar(range(4),vals,color=cols);ax.bar_label(bars,fmt='%.0f' if key not in ['IDF1','HOTA'] else '%.3f',padding=3,fontsize=9);ax.set_xticks(range(4),['V71','Frozen\n+ motion','Joint YOLO\nmotion OFF','Joint YOLO\n+ motion'],fontsize=8);ax.set_title(key+(' down' if key not in ['IDF1','HOTA'] else ' up'));ax.set_ylim(0,max(vals)*1.2);ax.grid(axis='y',alpha=.1)
fig.suptitle('Validation 04/05/11 | seed 20261201 only | not independent test',fontsize=14);fig.savefig(R/'tracking_comparison.png',dpi=190);plt.close(fig)
deltas=[]
for arm in order[1:]:
 a=rr[arm];ref=rr['V71'];delta={k:float(a[k])-float(ref[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']};eligible=delta['FN']<0 and all(delta[k]<=0 for k in ['FP','IDSW','Frag']) and all(delta[k]>=0 for k in ['IDF1','HOTA']);deltas.append(dict(arm=arm,eligible=eligible,**delta))
fields=['arm','FN','FP','IDSW','Frag','IDF1','HOTA']
with (R/'comparison.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(dict(arm=a,**{k:rr[a][k] for k in fields[1:]}) for a in order)
summary=dict(seed=p['seed'],joint_gradients_proven=summaries['joint_motion']['motion_only_gradient']['9']>0 and summaries['joint_motion']['motion_only_gradient']['15']>0,YOLO_weights_updated=summaries['joint_motion']['changed_YOLO_tensors'],frozen_YOLO_unchanged=summaries['frozen_motion']['changed_YOLO_tensors']==0,delta_vs_V71=deltas,joint_motion_minus_joint_detector={k:float(rr['joint_motion'][k])-float(rr['joint_detector'][k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']},independent_test=False,single_seed_pilot=True,all_arms_reported=True,no_09_13_or_V67=True,final_epoch_fixed=2,decision='Retain V71; no trained arm meets all predeclared conditions.' if not any(r['eligible'] for r in deltas) else 'A candidate meets development conditions in this one-seed pilot only; independent validation remains required.')
(R/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
# Scene heterogeneity: do not hide opposite FN changes behind the aggregate.
allrows=read(R/'tracking/validation/metrics.csv');scenes=p['scenes'];fig,axes=plt.subplots(1,2,figsize=(11,3.3),layout='constrained')
for ax,key in zip(axes,['FN','IDSW']):
 vals=[]
 for scene in scenes:
  a=next(x for x in allrows if x['sequence']==scene and x['variant']=='joint_motion_s20261201');z=next(x for x in allrows if x['sequence']==scene and x['variant']=='V71_s20261201');vals.append(float(a[key])-float(z[key]))
 bars=ax.bar(range(3),vals,color=['#16857c' if v<0 else '#c88b52' for v in vals]);ax.bar_label(bars,fmt='%+.0f',padding=3);ax.axhline(0,color='#647982',lw=1);ax.set(xticks=range(3),xticklabels=['Scene 04','Scene 05','Scene 11'],ylabel='Joint motion minus V71',title=key+' delta (negative = fewer errors)');lo=min(vals);hi=max(vals);ax.set_ylim(min(0,lo)*1.22-5,max(500 if key=='FN' else 8,max(0,hi)*1.25+5))
fig.suptitle('Aggregate FN improves, but FN increases on 05 and 11',fontsize=14);fig.savefig(R/'scene_deltas.png',dpi=190);plt.close(fig)
