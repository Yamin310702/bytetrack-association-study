"""Scientific figures from completed diagnostic results and allowed MOT17 images."""
import common89 as c
import json,csv,os,collections,numpy as np
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/v89_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
def read(p):return list(csv.DictReader(p.open()))
LABELS={'head_changes_prior_correct_assignment':'Head changes prior correct assignment','all_correct_allowed_rewards_nonpositive':'Correct edges have final reward <= 0','positive_correct_edge_loses_assignment':'Positive correct edge loses assignment','old_track_committed_other_box':'Old track selects another box','IoU_gate_rejects_correct_boxes':'Correct boxes fail IoU gate','low_score_gap_ineligible':'Low-score gap is ineligible','old_track_also_has_GT_overlapping_box_CLEAR_chose_another':'Old ID also has a GT-overlapping box','old_track_not_live':'Old track no longer live','old_track_expired':'Old track expires','no_eligible_stage_record':'No eligible stage record'}
def main():
 p=c.verify();d=json.loads((c.OUT/'analysis.json').read_text());ev=json.loads((c.OUT/'case_evidence.json').read_text());plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#294b54','axes.labelcolor':'#294b54'})
 mm={r['variant']:r for r in read(c.OUT/'tracking/validation/combined_metrics.csv')};fig,axes=plt.subplots(1,3,figsize=(13,2.8),layout='constrained');xx=np.arange(3)
 for ax,key,title in zip(axes,['IDSW','IDF1','FN'],['ID switches (lower better)','IDF1 (higher better)','False negatives (lower better)']):
  for i,arm in enumerate(['motion_only','joint']):
   vv=[float(mm[f'{arm}_s{s}'][key])-float(mm['V82'][key]) for s in p['seeds']];bars=ax.bar(xx+(i-.5)*.34,vv,.31,color=['#9badbc','#137f79'][i],label=['Trained motion only','Full V88'][i]);ax.bar_label(bars,labels=[f'{v:+.2f}' if key=='IDF1' else f'{v:+.0f}' for v in vv],padding=3,fontsize=8)
  ax.axhline(0,color='#b64e70',ls='--',label='V82 = 0');ax.set_xticks(xx,['S1','S2','S3']);ax.set_title('Change vs V82: '+title,fontsize=10);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.margins(y=.35);ax.legend(fontsize=7,loc='best')
 fig.savefig(c.OUT/'component_controls.png',dpi=190);plt.close(fig)
 cc=collections.Counter()
 for rr in d['first_rejection_counts'].values():cc.update(rr)
 cc=sorted(cc.items(),key=lambda x:-x[1]);fig,ax=plt.subplots(figsize=(11.8,3.4),layout='constrained');bars=ax.barh(np.arange(len(cc)),[v for k,v in cc],color=['#187f79' if k=='head_changes_prior_correct_assignment' else '#8fa7b4' for k,v in cc]);ax.set_yticks(np.arange(len(cc)),[LABELS.get(k,k) for k,v in cc],fontsize=9);ax.invert_yaxis();ax.bar_label(bars,padding=4);ax.set_xlim(0,max(v for k,v in cc)*1.18);ax.set_xlabel('Seed-specific joint-only switch records (not independent examples)');ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True);fig.savefig(c.OUT/'first_rejection_causes.png',dpi=190);plt.close(fig)
 # Choose illustrations by a fixed chronological rule, never to select a model or threshold.
 order=sorted(ev,key=lambda e:(e['case']['scene'],e['case']['first_useful_frame'],e['case']['method']));first=next(e for e in order if e['case']['case']=='joint_s20261201:MOT17-04-FRCNN:G63:563');second=next((e for e in order if e['case']['memory_removal_restores_unique_owner'] and e['case']['primary_first_rejection']!=first['case']['primary_first_rejection']),None)
 if second is None:second=next((e for e in order if e['case']['primary_first_rejection']!=first['case']['primary_first_rejection']),next(e for e in order if e['case']['case']!=first['case']['case']))
 selected=[first,second];images=[];fullinputs=c.a.b.b.c.verify()['full_inputs']
 for n,e in enumerate(selected,1):
  r=e['case'];seq=r['scene'];g=r['GT'];ff=r['first_useful_frame'];inp=next(x for x in fullinputs if x['sequence']==seq);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);qq=e['first_queries'];q=next((q for q in qq if q['prior_choice'] is not None and any(a['det_index']==q['prior_choice'] and a['target_IoU']>=.5 for a in q['candidates'])),qq[0] if qq else None);fig,axes=plt.subplots(1,3,figsize=(13.2,4.2),layout='constrained')
  for ax,f in zip(axes[:2],[max(1,ff-1),ff]):
   im=plt.imread(c.a.b.Path(inp['images'])/f'{f:06d}.jpg');ax.imshow(im);rr=gt[(gt[:,0]==f)&(gt[:,6]!=0)&(gt[:,7]==1)];target=rr[rr[:,1]==g];boxes=[]
   if len(target):b=target[0,2:6].copy();b[2:]+=b[:2];boxes.append(b);ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,color='#14a381',lw=2,label=f'GT person {g}'))
   if f==ff and q is not None:
    b=np.array(q['prediction']);boxes.append(b);ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,color='#a44275',lw=1.7,ls='--',label=f'Old ID {r["old_ID"]} prediction'))
    keep=[a for a in q['candidates'] if a['det_index'] in [q['prior_choice'],q['actual_choice']]]
    for a in keep:
     b=np.array(a['box']);boxes.append(b);color='#198bb6' if a['det_index']==q['prior_choice'] else '#db8f2a';ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,color=color,lw=1.6,ls=':',label=f'D{a["det_index"]} '+('prior choice' if a['det_index']==q['prior_choice'] else 'V88 choice')))
   if boxes:
    zz=np.array(boxes);mn=zz[:,:2].min(0);mx=zz[:,2:].max(0);pad=max((mx[1]-mn[1])*.3,30);ax.set_xlim(max(0,mn[0]-pad),min(im.shape[1],mx[0]+pad));ax.set_ylim(min(im.shape[0],mx[1]+pad),max(0,mn[1]-pad))
   ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'Original frame {f}'+(' / first useful-box rejection' if f==ff else ' / previous frame'),fontsize=10);ax.legend(loc='lower left',fontsize=7,framealpha=.94)
  ax=axes[2]
  if q is not None:
   aa=[a for a in q['candidates'] if a['target_IoU']>=.5 or a['det_index']==q['actual_choice']];aa=aa[:4]
   if aa:
    yy=np.arange(len(aa));b1=ax.barh(yy-.16,[a['prior_reward'] for a in aa],.3,color='#9badbc',label='Before V88 head');b2=ax.barh(yy+.16,[a['final_reward'] for a in aa],.3,color='#137f79',label='After V88 head');ax.bar_label(b1,fmt='%.3f',padding=3,fontsize=8);ax.bar_label(b2,fmt='%.3f',padding=3,fontsize=8);ax.margins(x=.3);ax.set_yticks(yy,[f'D{a["det_index"]}\nGT-IoU {a["target_IoU"]:.2f}' for a in aa],fontsize=8);ax.axvline(0,color='#b64e70',ls='--');ax.set_xlabel('Matching reward (must be > 0)');ax.invert_yaxis();ax.legend(fontsize=8,loc='best');ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
   ch=lambda k:'unmatched' if k is None else f'D{k}'
   ax.set_title(f'Old ID {r["old_ID"]} / {q["stage"]}\nprior {ch(q["prior_choice"])} → V88 {ch(q["actual_choice"])}',fontsize=10)
  fig.suptitle(f'{seq[6:8]} / G{g} / seed {r["method"][-1]}: rejection at {ff}; CLEAR IDSW {r["old_ID"]}→{r["new_ID"]} at {r["switch_frame"]}',fontsize=12);path=c.OUT/f'case_{n}.png';fig.savefig(path,dpi=190);plt.close(fig);images.append(dict(index=n,case=r['case'],path=str(path),query_stage=q['stage'] if q else None,query=q,case_data=r,memory_restoration_tests=e['memory_restoration_tests']))
 c.save(c.OUT/'illustrations.json',images);c.save(c.OUT/'illustration_selection.json',dict(first='Previously discussed clean-memory case G63 at563, seed1; earlier border-cropped illustration replaced for legibility.',second='Chronologically first memory-restoration example with a different first-rejection category.',all_cases_retained=True,no_model_or_threshold_selection=True));print('FIGURES READY',[(x['case'],x['case_data']['primary_first_rejection']) for x in images])
if __name__=='__main__':main()
