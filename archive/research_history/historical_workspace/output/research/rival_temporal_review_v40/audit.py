"""Read-only temporal evidence audit; no training or original-label modification."""
from pathlib import Path
import json,csv,hashlib,collections,os
os.environ['MPLCONFIGDIR']='/private/tmp/v40_mpl';os.environ['XDG_CACHE_HOME']='/private/tmp/v40_cache'
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE/'results';V39=HERE.parent/'real_rival_collection_v39/results'
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=json.loads((V39/'plan.json').read_text());records=json.loads((V39/'all_review_records.json').read_text());assert len(records)==210
inputs={i['sequence']:i for i in plan['inputs']};gt={};images={}
for s,i in inputs.items():
 assert sha(i['GT'])==i['GT_sha256'];a=np.loadtxt(i['GT'],delimiter=',',ndmin=2);gt[s]={int(f):a[a[:,0]==f] for f in np.unique(a[:,0])};images[s]=Path(i['GT']).parents[1]/'img1'
def geometry(box,rows):
 a=np.array(box,float);b=rows[:,2:6].copy();b[:,2:]+=b[:,:2];wh=np.maximum(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]),0);inter=wh.prod(1);area=max(float(np.maximum(a[2:]-a[:2],0).prod()),1e-12);aa=np.maximum(b[:,2:]-b[:,:2],0).prod(1);union=area+aa-inter;ov=np.divide(inter,union,out=np.zeros_like(inter),where=union>0);valid=(rows[:,6]!=0)&(rows[:,7]==1);good=np.flatnonzero(valid&(ov>=.5));ignored=np.flatnonzero(~valid&(ov>=.5));ctr=(b[:,:2]+b[:,2:])/2;inside=((ctr>a[:2])&(ctr<a[2:])).all(1);mixed=valid&inside&(inter/area>=.2)
 if len(good)==1:mixed[good[0]]=False
 reason='pure_unique'
 if len(good)==0:reason='no_unique_valid_IoU_owner'
 elif len(good)>1:reason='multiple_valid_IoU_owners'
 elif len(ignored):reason='ignored_GT_overlap'
 elif mixed.any():reason='mixed_person_crop'
 order=[int(j) for j in np.argsort(ov)[::-1] if valid[j] and ov[j]>=.1][:4]
 return dict(strict_reason=reason,raw_unique_GT=int(rows[good[0],1]) if len(good)==1 else None,strict_owner=int(rows[good[0],1]) if reason=='pure_unique' else None,mixed_GT=[int(v) for v in rows[mixed,1]],overlapping_valid=[dict(GT=int(rows[j,1]),IoU=float(ov[j]),fraction_detection=float(inter[j]/area)) for j in order])
boxrows=[];audits=[];source_reasons=collections.Counter();current_reasons=collections.Counter()
for r in records:
 rr=gt[r['sequence']][r['frame']];details=[geometry(b,rr) for b in r['candidate_boxes']];assert [d['strict_owner'] for d in details]==r['candidate_owners']
 hist=[dict(role='anchor',frame=f,box=b) for f,b in zip(r['anchor_frames'],r['anchor_boxes'])]+[dict(role='recent',frame=f,box=b) for f,b in zip(r['recent_frames'],r['recent_boxes'])]+[dict(role='gallery',frame=r['gallery_frame'],box=r['gallery_box'])]
 source=[]
 for h in hist:
  d=geometry(h['box'],gt[r['sequence']][h['frame']]);source.append(dict(role=h['role'],frame=h['frame'],**d));source_reasons[d['strict_reason']]+=1
 for j,d in enumerate(details):
  current_reasons[d['strict_reason']]+=1;boxrows.append(dict(query_id=r['query_id'],sequence=r['sequence'],frame=r['frame'],kind=r['kind'],stage=r['stage'],source_GT=r['source_GT'],candidate=j,label=r['labels'][j],strict_reason=d['strict_reason'],raw_unique_GT=d['raw_unique_GT'],strict_owner=d['strict_owner'],mixed_GT=';'.join(map(str,d['mixed_GT'])),best_valid_GT=d['overlapping_valid'][0]['GT'] if d['overlapping_valid'] else '',best_valid_IoU=d['overlapping_valid'][0]['IoU'] if d['overlapping_valid'] else ''))
 audits.append(dict(query_id=r['query_id'],kind=r['kind'],sequence=r['sequence'],frame=r['frame'],stage=r['stage'],missing=r['missing'],source_GT=r['source_GT'],source_failure=r['source_failure'],source_geometry=source,candidate_geometry=details,original_labels=r['labels'],current_raw_owners=[d['raw_unique_GT'] for d in details]))
save(R/'geometry_audit.json',audits);write(R/'candidate_audit.csv',boxrows)
# Temporal figures cover all 6 auto events and all unique low-score recovery review events.
selected=[];seen=set()
for r in records:
 if r['kind']!='auto' and r['stage']!='recovery':continue
 key=(r['sequence'],r['frame'],r['source_GT'],r['stage'])
 if key in seen:continue
 seen.add(key);selected.append(r)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#faf9f5'})
figrows=[]
for k,r in enumerate(selected):
 a=next(a for a in audits if a['query_id']==r['query_id']);ids={r['source_GT']}|{d['raw_unique_GT'] for d in a['candidate_geometry'] if d['raw_unique_GT'] is not None};ids|={g for d in a['candidate_geometry'] for g in d['mixed_GT']};ids.discard(None);last=r['recent_frames'][-1];f=r['frame'];n=inputs[r['sequence']]['info']['validation_frames'];ff=[max(1,last-1),last,max(last+1,f-1),f,min(n,f+1),min(n,f+2)];ff=list(dict.fromkeys(ff))
 while len(ff)<6:
  extra=max(1,min(ff)-1)
  if extra in ff:break
  ff.insert(0,extra)
 boxes=list(r['candidate_boxes'])+list(r['recent_boxes'])
 for t in ff:
  for g in gt[r['sequence']].get(t,[]):
   if int(g[1]) in ids:boxes.append([g[2],g[3],g[2]+g[4],g[3]+g[5]])
 bb=np.asarray(boxes);lo=bb[:,:2].min(0);hi=bb[:,2:].max(0);pad=np.maximum((hi-lo)*.2,15);lo=np.maximum(lo-pad,0);hi=np.minimum(hi+pad,[inputs[r['sequence']]['info']['width'],inputs[r['sequence']]['info']['height']]);fig,axes=plt.subplots(2,3,figsize=(13,7));paths=[]
 for ax,t in zip(axes.flat,ff):
  p=images[r['sequence']]/f'{t:06d}.jpg';assert p.exists();paths.append(dict(frame=t,path=str(p),sha256=sha(p)));img=np.asarray(Image.open(p).convert('RGB'));ax.imshow(img);ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'Frame {t}'+(' | QUERY' if t==f else (' | last observed' if t==last else '')),fontsize=10)
  for g in gt[r['sequence']].get(t,[]):
   if int(g[1]) not in ids:continue
   col='#286087' if int(g[1])==r['source_GT'] else '#d17a32';x,y,w,h=g[2:6];ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=col,lw=1.6));ax.text(x,y+max(3,h*.03),f'GT {int(g[1])}',va='top',fontsize=8,color='white',bbox=dict(facecolor=col,edgecolor='none',alpha=.85),clip_on=True)
  if t==f:
   for j,b in enumerate(r['candidate_boxes']):
    x,y,x2,y2=b;col='#248b70' if r['labels'][j]==1 else ('#c1484a' if r['labels'][j]==0 else '#686868');ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor=col,lw=1.5,linestyle='--'));ax.text(x2,y2,f'C{j}',fontsize=8,color='white',ha='right',va='bottom',bbox=dict(facecolor=col,edgecolor='none',alpha=.85),clip_on=True)
 for ax in list(axes.flat)[len(ff):]:ax.axis('off')
 fig.suptitle(f'{r["sequence"]} | source GT {r["source_GT"]} | query {f} | {r["stage"]} | missing {r["missing"]}\nSolid: GT source / other person | Dashed: detections | Review only',fontsize=12,fontweight='bold');fig.tight_layout(rect=[0,.03,1,.9]);fig.text(.02,.012,'Later frames are evidence for label review only; not model inputs. GT labels and visual evidence can remain uncertain.',fontsize=9,color='#52636c');target=R/'figures'/f'temporal_{k:02}.png';target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=125);plt.close(fig);figrows.append(dict(query_id=r['query_id'],sequence=r['sequence'],frame=f,source_GT=r['source_GT'],kind=r['kind'],stage=r['stage'],missing=r['missing'],figure=str(target.relative_to(R)),frames=ff,image_sources=paths))
save(R/'temporal_gallery.json',figrows);save(R/'audit_summary.json',dict(records=210,auto_contexts=7,unique_auto_events=6,recovery_review_contexts=sum(r['stage']=='recovery' and r['kind']=='review_only' for r in records),temporal_figures=len(figrows),candidate_box_reasons=dict(current_reasons),source_observation_reasons=dict(source_reasons),training=False,original_labels_modified=False,all_current_owners_reproduced=True,validation_or_test_read=False));save(R/'source_manifest.json',dict(prior_inputs={str(V39/n):sha(V39/n) for n in ['plan.json','all_review_records.json','verification.json']},GT={i['GT']:i['GT_sha256'] for i in plan['inputs']},audit_source_sha256=sha(__file__)));print('TEMPORAL AUDIT DONE',len(figrows),dict(current_reasons),flush=True)
