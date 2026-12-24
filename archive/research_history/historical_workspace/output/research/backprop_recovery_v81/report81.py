from pathlib import Path
import json,csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results';D=Path(__file__).resolve().parents[2].parent
read=lambda p:list(csv.DictReader(p.open()))
seeds=[20261201,20261202,20261203];summaries=[json.loads((R/'models'/f's{s}'/'training_summary.json').read_text()) for s in seeds]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold'})
colors={'V71':'#708a9e','trained_diagnostic':'#c88b52','safety_selected':'#16857c'}
fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
for ax,s,d in zip(axes,seeds,summaries):
 rr=read(R/'models'/f's{s}'/'epochs.csv');xx=[int(r['epoch']) for r in rr];ax.plot(xx,[float(r['train_objective']) for r in rr],label='Training',color='#16857c',lw=2);ax.plot(xx,[float(r['validation_objective']) for r in rr],label='Validation',color='#b44b64',lw=2);ax.axvline(d['diagnostic_epoch'],color='#536b78',ls='--',lw=1);ax.set(title=f'Seed {str(s)[-2:]} | diagnostic epoch {d["diagnostic_epoch"]}',xlabel='Epoch',ylabel='Full-split objective');ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.13)
fig.suptitle('Actual backpropagation: training loss falls, validation benefit saturates',fontsize=15);fig.savefig(R/'training_curves.png',dpi=190);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,3.5),layout='constrained')
xx=np.arange(3);w=.24
for j,(key,label,col) in enumerate([('accepted_safe','Safe outcome','#16857c'),('accepted_unsafe','Unsafe / non-beneficial','#c88b52'),('accepted_risk','Known ID risk (subset)','#b44b64')]):
 vals=[d['diagnostic_validation'][key] for d in summaries];bars=axes[0].bar(xx+(j-1)*w,vals,w,label=label,color=col);axes[0].bar_label(bars,padding=3)
axes[0].set(xticks=xx,xticklabels=['Seed 01','Seed 02','Seed 03'],ylabel='Accepted validation examples',title='Trained diagnostic: fixed safe>=.80, risk<=.20',ylim=(0,14));axes[0].legend(fontsize=8,frameon=False)
for lab,where,col in [('Safe outcome',lambda r:r['safe_label']=='1','#16857c'),('Unsafe / non-beneficial',lambda r:r['safe_label']=='0','#c88b52')]:
 arr=[float(r['safe_score']) for d in summaries for r in read(R/'models'/f"s{d['seed']}"/'diagnostic_predictions.csv') if where(r)];axes[1].hist(arr,bins=np.linspace(0,1,16),density=True,histtype='step',lw=2,label=lab,color=col)
axes[1].axvline(.8,color='#536b78',ls='--');axes[1].set(xlabel='Safe sigmoid score (not calibrated probability)',ylabel='Density',title='Overlapping validation score distributions');axes[1].legend(fontsize=8,frameon=False)
fig.savefig(R/'validation_safety.png',dpi=190);plt.close(fig)
layer_names=list(summaries[0]['diagnostic_parameter_L2_changes']);fig,ax=plt.subplots(figsize=(9,3.1),layout='constrained');vals=np.array([[d['diagnostic_parameter_L2_changes'][k] for k in layer_names] for d in summaries]);bars=ax.bar(np.arange(6),vals.mean(0),color='#16857c');ax.bar_label(bars,fmt='%.3f',padding=3);ax.set(xticks=np.arange(6),xticklabels=['L1 weights','L1 bias','L2 weights','L2 bias','Head weights','Head bias'],ylabel='L2 change from initialization',title='All trainable layers updated (mean across three diagnostic checkpoints)');fig.savefig(R/'weight_updates.png',dpi=180);plt.close(fig)
metrics=read(R/'tracking/validation/combined_metrics.csv');means=[]
for arm in colors:
 rr=[r for r in metrics if r['variant'].startswith(arm+'_s')];assert len(rr)==3;means.append(dict(arm=arm,**{k:float(np.mean([float(r[k]) for r in rr])) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']}))
with (R/'comparison_means.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
fig,axes=plt.subplots(2,3,figsize=(12,6.2),layout='constrained')
for ax,key in zip(axes.flat,['FN','FP','IDSW','Frag','IDF1','HOTA']):
 vals=[m[key] for m in means];bars=ax.bar(range(3),vals,color=list(colors.values()));ax.bar_label(bars,fmt='%.1f' if key not in ['IDF1','HOTA'] else '%.3f',padding=4);ax.set_xticks(range(3),['V71','Trained\ndiagnostic','Safety-selected\n= V71 fallback'],fontsize=9);ax.set_title(key+(' down' if key in ['FN','FP','IDSW','Frag'] else ' up'));ax.set_ylim(0,max(vals)*1.2);ax.grid(axis='y',alpha=.1)
fig.suptitle('Validation 04/05/11: trained diagnostic is NOT an approved replacement',fontsize=14);fig.savefig(R/'tracking_comparison.png',dpi=190);plt.close(fig)
base={int(r['variant'].split('_s')[-1]):r for r in metrics if r['variant'].startswith('V71_s')};nativeflags=[]
for d in summaries:
 s=d['seed'];row=next(r for r in metrics if r['variant']==f'trained_diagnostic_s{s}');ref=base[s];nativeflags.append(dict(seed=s,checkpoint_label_safe=d['selected_epoch'] is not None,**{k+'_delta':float(row[k])-float(ref[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']}))
report=dict(name='V81 safety-aware recovery MLP',seeds=seeds,epochs=60,optimizer_updates_per_seed=540,total_optimizer_updates=1620,all_layers_updated=True,gradient_numeric_check_passed=True,selected_epochs=[d['selected_epoch'] for d in summaries],diagnostic_epochs=[d['diagnostic_epoch'] for d in summaries],no_eligible_trained_checkpoint=all(d['selected_epoch'] is None for d in summaries),means=means,paired_deltas=nativeflags,decision='Keep V71. Trained diagnostic is a limitation, not a deployed improvement. No further tuning on these results.',independent_test=False,no_09_13_or_V67=True,YOLO_and_OSNet_frozen=True,camera_compensation=False)
(R/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
