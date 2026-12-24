from pathlib import Path
import json,csv,collections,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
H=Path(__file__).resolve().parent;P=H/'results';O=H/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
navy='#162b46';teal='#087f8c';pink='#c55070';gold='#d69d32'
def save(name):plt.savefig(O/name,dpi=180,bbox_inches='tight');plt.close()
a=json.loads((P/'analysis.json').read_text());s=json.loads((P/'audit_summary.json').read_text());roots=json.loads((P/'source_origins.json').read_text())
f,axs=plt.subplots(1,2,figsize=(12,3.3));x=np.arange(3);loss=[177,140,142];gain=[76,131,130]
axs[0].bar(x-.18,loss,.34,color=pink,label='V82 hits lost');axs[0].bar(x+.18,gain,.34,color=teal,label='New hits gained')
for i,(l,g) in enumerate(zip(loss,gain)):
 axs[0].text(i-.18,l+4,str(l),ha='center');axs[0].text(i+.18,g+4,str(g),ha='center')
axs[0].set(xticks=x,xticklabels=['Seed 1','Seed 2','Seed 3'],ylim=(0,220),ylabel='GT-frame observations',title='Extra FN = losses minus gains');axs[0].legend(fontsize=9,loc='upper right')
for vals,col,lab,shift in [([3239]*3,navy,'V82',-.24),([3233,3230,3231],gold,'Trained motion only',0),([3340,3248,3251],pink,'Full bounded model',.24)]:
 axs[1].bar(x+shift,vals,.23,color=col,label=lab)
 for i,v in enumerate(vals):axs[1].text(i+shift,v+4,str(v),ha='center',fontsize=8,rotation=90)
axs[1].set(xticks=x,xticklabels=['Seed 1','Seed 2','Seed 3'],ylim=(3180,3410),ylabel='FN (axis begins at 3180)',title='Frozen residual-off control');axs[1].legend(fontsize=8,loc='upper right');f.tight_layout();save('accounting.png')
labels=['Other box selected; head-off does not restore','Output exists; native GT assignment differs','Old source expired / not live','High stage consumes source before low stage','Positive edges lose global assignment','Low-score recovery gap ineligible','Residual changes prior assignment','No confirmed source; low box cannot create ID','IoU gate rejects linked source','Original nonpositive rejection remains']
keys=['source_matches_other_box_without_local_head_restoration','output_present_native_assignment_conflict','previous_source_expired_or_not_live','earlier_high_stage_uses_source_before_correct_low','positive_correct_edges_lose_global_assignment','low_score_recovery_gap_ineligible','residual_changes_prior_assignment','no_linked_confirmed_source_low_score_no_birth','IoU_gate_rejects_linked_source','prior_nonpositive_rejection_preserved_by_bound']
f,ax=plt.subplots(figsize=(11.8,4.2));v=[s['ordered_primary_reasons'][k] for k in keys];y=np.arange(10);ax.barh(y,v,color=[teal,navy,gold,gold,teal,gold,pink,gold,navy,navy]);ax.set(yticks=y,yticklabels=labels,xlim=(0,185),xlabel='Seed-specific GT-frame observations (459 total)');ax.invert_yaxis()
for i,n in enumerate(v):ax.text(n+2,i,str(n),va='center',weight='bold')
f.tight_layout();save('blocking_stages.png')
root=next(x for x in roots if x['GT']==119 and x['method']=='bound_only_s20261202' and x['first_extra_FN']==382);q=root['first_residual_changed_correct_choice'];edges={r['det_index']:r for r in q['candidate_evidence']}
f,ax=plt.subplots(figsize=(7.5,2.9));xx=np.arange(2)
for j,(k,col,lab) in enumerate([(35,teal,'D35: GT119-compatible'),(50,pink,'D50: ambiguous ownership')]):
 vals=[edges[k]['prior_reward'],edges[k]['final_reward']];ax.bar(xx+(j-.5)*.32,vals,.3,color=col,label=lab)
 for i,v in enumerate(vals):ax.text(i+(j-.5)*.32,v+.07,f'{v:.3f}',ha='center',fontsize=10)
ax.set(xticks=xx,xticklabels=['Original prior on same state','After bounded residual'],ylim=(0,7.5),ylabel='Assignment reward');ax.legend(fontsize=9,loc='upper right');f.tight_layout();save('rank_reversal.png')
IMG=Path('/Users/yaminmyataung/Downloads/MOT17/train/MOT17-04-FRCNN/img1');GT=IMG.parent/'gt/gt.txt';g=np.loadtxt(GT,delimiter=',',ndmin=2)
def gtbox(frame,tid):
 r=g[(g[:,0]==frame)&(g[:,1]==tid)&(g[:,6]!=0)&(g[:,7]==1)][0];b=r[2:6].copy();b[2:]+=b[:2];return b

def annotate(ax,frame,tid,boxes,title):
 im=Image.open(IMG/f'{frame:06d}.jpg');bb=gtbox(frame,tid);cx=(bb[0]+bb[2])/2;cy=(bb[1]+bb[3])/2;w=310;h=290;left=max(0,min(im.width-w,cx-w/2));top=max(0,min(im.height-h,cy-h/2));ax.imshow(im);ax.set_xlim(left,left+w);ax.set_ylim(top+h,top);ax.axis('off');ax.set_title(title,fontsize=12,color=navy)
 for b,col,lab,ls in [(bb,'#ffd64a',f'GT {tid}','-')]+boxes:
  ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,edgecolor=col,linewidth=2.2,linestyle=ls));ax.plot([],[],color=col,label=lab,ls=ls)
 ax.legend(loc='lower left',fontsize=8,framealpha=.92)
f,axs=plt.subplots(1,2,figsize=(10,3.6));annotate(axs[0],382,119,[(edges[35]['box'],teal,'D35: prior choice','-'),(q['prediction'],navy,'Prediction','--')],'Frame 382 | prior chooses D35');annotate(axs[1],382,119,[(edges[50]['box'],pink,'D50: bounded choice','-')],'Same frame | bounded chooses D50');f.tight_layout();save('GT119_boxes.png')
f,axs=plt.subplots(1,3,figsize=(11.5,3.3))
for ax,ff in zip(axs,[426,443,457]):
 r=next(x for x in s['GT87_lifecycle_example'] if x['frame']==ff);d=max(r['useful'],key=lambda x:x['GT_IoU']);annotate(ax,ff,87,[(d['box'],teal,f'Detection score {d["score"]:.3f}','-')],f'Frame {ff} | missing gap {r["missing_gap"]}')
f.tight_layout();save('GT87_lifecycle.png')
root=next(x for x in roots if x['GT']==75 and x['method']=='bound_only_s20261201');q=root['first_residual_changed_correct_choice'];bad=root['first_bad_observation'];f,axs=plt.subplots(1,2,figsize=(10,3.5))
annotate(axs[0],426,75,[(bad['box'],pink,'D27: both prior & bounded','-'),(gtbox(426,74),navy,'GT74','--')],'Frame 426 | ambiguity already present')
annotate(axs[1],432,75,[(q['prior_choice']['box'],teal,'D30: prior choice','-'),(q['actual_choice']['box'],pink,'D29: bounded choice','-')],'Frame 432 | residual changes ranking')
f.tight_layout();save('GT75_cascade.png')
print('Six figures written',O)
