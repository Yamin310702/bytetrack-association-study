"""Render scientific review figures from existing MOT images; do not alter labels."""
import common as c
import json,gzip,collections,os,html,hashlib
os.environ['MPLCONFIGDIR']='/private/tmp/v39_mpl';os.environ['XDG_CACHE_HOME']='/private/tmp/v39_cache'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np

def main():
 plan=c.verify();inv=json.loads((c.OUT/'inventory.json').read_text());allrows=[];review=[]
 for e in inv:
  p=c.OUT/e['path']
  with gzip.open(p.with_suffix('.audit.json.gz'),'rt') as h:allrows+=json.load(h)
  with gzip.open(p.with_suffix('.review.json.gz'),'rt') as h:review+=json.load(h)
 for r in review:r['query_id']='review_'+hashlib.sha256(json.dumps([r['sequence'],r['frame'],r['source_track'],r['stage'],r['generator'],r['review_reason'],r['candidate_boxes']]).encode()).hexdigest()[:16]
 def outcome(r):return 'different-person chosen' if r['actual_selected_label']==0 else ('correct candidate chosen' if r['actual_selected_label']==1 else 'no candidate selected for this source')
 auto=[]
 for r in allrows:auto.append(dict(query_id=r['query_id'],event_id=r['event_id'],sequence=r['sequence'],frame=r['frame'],source_GT=r['source_GT'],stage=r['stage'],missing=r['missing'],generator=r['generator'],candidate_count=len(r['labels']),positive_candidates=r['labels'].count(1),negative_candidates=r['labels'].count(0),unknown_candidates=r['labels'].count(-1),outcome=outcome(r),human_review='pending'))
 c.write(c.OUT/'examples.csv',auto)
 # Deterministic review sample: long-gap / low-score sources first, then wrong selections.
 ordered=sorted(allrows,key=lambda r:(not(2<=r['missing']<=4),r['stage']=='high',r['actual_selected_label']!=0,r['sequence'],r['frame'],r['generator']))
 chosen=[];used=set();near=collections.defaultdict(list)
 for r in ordered:
  key=r['event_id'];ik=(r['sequence'],r['source_GT'],r['stage'])
  if key in used or any(abs(r['frame']-f)<12 for f in near[ik]):continue
  chosen.append(('auto',r));used.add(key);near[ik].append(r['frame'])
  if len(chosen)>=18:break
 # Excluded examples are visibly marked as review-only, labels not eligible for training.
 buckets=set()
 for r in sorted(review,key=lambda r:(r['stage']!='recovery',r['stage']=='high',r['sequence'],r['frame'])):
  key=(r['sequence'],r['stage'],r['review_reason'])
  if key in buckets:continue
  buckets.add(key);chosen.append(('review_only',r))
  if sum(t=='review_only' for t,_ in chosen)>=9:break
 def imagepath(scene,f):return __import__('pathlib').Path(next(i['GT'] for i in plan['inputs'] if i['sequence']==scene)).parents[1]/'img1'/f'{f:06d}.jpg'
 def picture(scene,f):return np.asarray(Image.open(imagepath(scene,f)).convert('RGB'))
 def box(ax,b,col,label):
  x,y,x2,y2=b;ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,ec=col,lw=2));ax.text(x,y+min(10,(y2-y)*.04),label,color='white',fontsize=8,bbox=dict(facecolor=col,edgecolor='none',alpha=.9),va='top')
 def show(ax,img,bb):
  ax.imshow(img);a=np.asarray(bb);lo=a[:,:2].min(0);hi=a[:,2:].max(0);pad=np.maximum((hi-lo)*.22,15);lo=np.maximum(lo-pad,0);hi=np.minimum(hi+pad,[img.shape[1],img.shape[0]]);ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_xticks([]);ax.set_yticks([])
 cards=[];reviewrows=[]
 for j,(kind,r) in enumerate(chosen):
  sourcef=r['recent_frames'][-1];sourcebox=r['recent_boxes'][-1];cur=picture(r['sequence'],r['original_frame']);old=picture(r['sequence'],sourcef);pos=[i for i,l in enumerate(r['labels']) if l==1];neg=[i for i,l in enumerate(r['labels']) if l==0];indices=[]
  if pos:indices.append(pos[0])
  if neg:indices.append(neg[0])
  for i in range(len(r['labels'])):
   if i not in indices:indices.append(i)
  indices=indices[:2];fig,axes=plt.subplots(1,4,figsize=(14,5),gridspec_kw={'width_ratios':[1,2,1,1]});fig.patch.set_facecolor('#faf9f5');plt.rcParams['font.family']='DejaVu Sans'
  show(axes[0],old,[sourcebox]);box(axes[0],sourcebox,'#286087','Source');axes[0].set_title(f'Previous observation\nframe {sourcef} | source GT {r["source_GT"]}',fontsize=10)
  show(axes[1],cur,r['candidate_boxes']);axes[1].set_title(f'Current candidate competition\nframe {r["frame"]} | {r["stage"]} | missing {r["missing"]}',fontsize=10)
  for i,b in enumerate(r['candidate_boxes']):
   col='#167e70' if r['labels'][i]==1 else ('#c45d40' if r['labels'][i]==0 else '#777777');mark=' *chosen' if r['selected_candidate_local']==i else '';box(axes[1],b,col,f'C{i}'+(' *' if mark else ''))
  for ax,i in zip(axes[2:],indices):
   b=r['candidate_boxes'][i];show(ax,cur,[b]);col='#167e70' if r['labels'][i]==1 else ('#c45d40' if r['labels'][i]==0 else '#777777');box(ax,b,col,f'C{i}');lab={1:'SAME (GT proxy)',0:'DIFFERENT (GT proxy)',-1:'UNKNOWN / excluded'}[r['labels'][i]];ax.set_title(f'C{i}: {lab}\nscore {r["candidate_scores"][i]:.3f} | IoU {r["candidate_IoUs"][i]:.3f}\ncosine {r["candidate_cosines"][i]:.3f}',fontsize=9)
  status='AUTO-LABELED RIVAL | manual review pending' if kind=='auto' else 'REVIEW ONLY | EXCLUDED FROM TRAINING';fig.suptitle(f'{r["sequence"]} · {r["generator"]}\n{status}',fontsize=13,fontweight='bold');fig.tight_layout(rect=[0,0,1,.88]);p=c.OUT/'figures'/f'example_{j:02}.png';p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=130);plt.close(fig)
  qid=r.get('query_id',f'review_{j:02}');cards.append(dict(kind=kind,query_id=qid,path=str(p.relative_to(c.OUT)),sequence=r['sequence'],frame=r['frame'],stage=r['stage'],missing=r['missing'],source_GT=r['source_GT'],generator=r['generator'],outcome=outcome(r) if kind=='auto' else r['review_reason']))
  reviewrows.append(dict(query_id=qid,kind=kind,sequence=r['sequence'],frame=r['frame'],source_GT=r['source_GT'],stage=r['stage'],missing=r['missing'],image=str(p.relative_to(c.OUT)),human_review='pending',corrected_source_GT='',candidate_owners=';'.join(str(x) for x in r['candidate_owners']),notes=''))
 c.write(c.OUT/'gallery_review_sample.csv',reviewrows);c.save(c.OUT/'gallery.json',cards)
 full=[]
 for kind,rows in [('auto',allrows),('review_only',review)]:
  for r in rows:
   full.append(dict(r,kind=kind,previous_image=str(imagepath(r['sequence'],r['recent_frames'][-1])),current_image=str(imagepath(r['sequence'],r['original_frame']))))
 c.save(c.OUT/'all_review_records.json',full)
 c.write(c.OUT/'human_review.csv',[dict(query_id=r['query_id'],kind=r['kind'],sequence=r['sequence'],frame=r['frame'],stage=r['stage'],missing=r['missing'],source_GT=r['source_GT'],candidate_owners=';'.join(str(g) for g in r['candidate_owners']),human_review='pending',corrected_source_GT='',corrected_candidate_labels='',notes='') for r in full])
 events={r['event_id']:r for r in allrows};unique=list(events.values());stage=collections.Counter(r['stage'] for r in unique);gaps=collections.Counter('0' if r['missing']==0 else ('1' if r['missing']==1 else ('2-4' if 2<=r['missing']<=4 else '5+')) for r in unique);identities={(r['sequence'],r['source_GT']) for r in unique};runs=0
 for key in {(r['sequence'],r['source_GT'],r['stage']) for r in unique}:
  ff=sorted({r['frame'] for r in unique if (r['sequence'],r['source_GT'],r['stage'])==key});runs+=sum(i==0 or f>ff[i-1]+1 for i,f in enumerate(ff))
 stats=dict(contexts=len(allrows),unique_events=len(unique),source_identities=len(identities),contiguous_identity_stage_runs=runs,stages_unique_events=dict(stage),missing_unique_events=dict(gaps),strict_recovery_gap2to4_unique_events=sum(r['stage']=='recovery' and 2<=r['missing']<=4 for r in unique),high_stage_gap2to4_unique_events=sum(r['stage']=='high' and 2<=r['missing']<=4 for r in unique),uncertain_review_examples=len(review),gallery_examples=len(cards),natural_frames=sum(i['info']['validation_frames']-i['collection_start_original']+1 for i in plan['inputs']),training_scenes_only=True,new_training=False,all_manual_reviews_pending=True);c.save(c.OUT/'collection_summary.json',stats);print(json.dumps(stats),flush=True)
if __name__=='__main__':main()
