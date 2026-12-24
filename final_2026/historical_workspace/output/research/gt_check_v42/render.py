from pathlib import Path
import json,os,html,collections
os.environ['MPLCONFIGDIR']='/private/tmp/v42_mpl';os.environ['XDG_CACHE_HOME']='/private/tmp/v42_cache'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE/'results';records=json.loads((R/'checked_records.json').read_text());summary=json.loads((R/'summary.json').read_text());selected=[];seen=set()
for r in records:
 if r['kind']!='auto':continue
 if r['GT_check']['event_id'] in seen:continue
 seen.add(r['GT_check']['event_id']);selected.append(r)
# Representative excluded cases: separate source-history failure and candidate-box failure.
buckets=set()
for r in sorted(records,key=lambda r:(r['stage']!='recovery',r['sequence'],r['frame'])):
 if r['kind']=='auto':continue
 reason=r.get('review_reason','unknown');key=(r['stage'],reason)
 if key in buckets:continue
 buckets.add(key);selected.append(r)
 if len(buckets)>=6:break
plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#faf9f5'})
figs=[]
def draw(ax,b,col,text,style='-'):
 x,y,x2,y2=b;ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor=col,linewidth=2,linestyle=style));ax.text(max(0,x),max(0,y)+(y2-y)*.04,text,color='white',fontsize=8,va='top',bbox=dict(facecolor=col,alpha=.88,edgecolor='none'),clip_on=True)
for k,r in enumerate(selected):
 fig,axes=plt.subplots(1,2,figsize=(12,6));panels=[(r['previous_image'],r['previous_GT_boxes'],[r['recent_boxes'][-1]],'Previous observation — frame '+str(r['recent_frames'][-1])),(r['current_image'],r['current_GT_boxes'],r['candidate_boxes'],'Current query — frame '+str(r['frame']))]
 for idx,(ax,(path,gts,dets,title)) in enumerate(zip(axes,panels)):
  img=np.asarray(Image.open(path).convert('RGB'));ax.imshow(img);bb=np.asarray(dets+[g['box'] for g in gts]);lo=bb[:,:2].min(0);hi=bb[:,2:].max(0);pad=np.maximum((hi-lo)*.2,12);lo=np.maximum(lo-pad,0);hi=np.minimum(hi+pad,[img.shape[1],img.shape[0]]);ax.set_xlim(lo[0],hi[0]);ax.set_ylim(hi[1],lo[1]);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,fontsize=12)
  for g in gts:
   col='#286087' if g['id']==r['source_GT'] else '#cc7c28' if g['valid'] else '#999999';draw(ax,g['box'],col,f'GT {g["id"]}'+(' ignored' if not g['valid'] else ''))
  for j,b in enumerate(dets):
   y=r['labels'][j] if idx==1 else -1;col='#177c69' if y==1 else '#c14d45' if y==0 else '#666666';x,z,x2,z2=b;ax.add_patch(Rectangle((x,z),x2-x,z2-z,fill=False,edgecolor=col,linewidth=2,linestyle='--'));ax.text(min(img.shape[1],x2),min(img.shape[0],z2),f'C{j}' if idx else 'observed box',ha='right',va='bottom',fontsize=8,color='white',bbox=dict(facecolor=col,edgecolor='none',alpha=.9),clip_on=True)
 fig.suptitle(f'{r["sequence"]} | source GT {r["source_GT"]} | {r["stage"]} | {r["kind"]}\nSolid: ground truth | Dashed: detector boxes',fontsize=13,fontweight='bold');fig.tight_layout(rect=[0,.20,1,.90]);lines=[]
 for j,a in enumerate(r['GT_check']['candidates']):
  withsource=next((g['IoU'] for g in a['overlaps'] if g['GT']==r['source_GT'] and g['valid']),0);lab={1:'SAME',0:'DIFFERENT',-1:'UNKNOWN'}[r['labels'][j]];lines.append(f'C{j}: strict owner GT {a["owner"]} | best IoU {a["best_IoU"]:.3f} | IoU with source {withsource:.3f} | {lab}')
 fig.text(.04,.12,'\n'.join(lines[:4]),fontsize=10,va='top');fig.text(.04,.015,'GT ownership agreement is a spatial-label check; not a guarantee of crop purity or full-trajectory ID correctness.',fontsize=9,color='#52636c');p=R/'figures'/f'GT_{k:02}.png';p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=135);plt.close(fig);figs.append(dict(query_id=r['query_id'],kind=r['kind'],sequence=r['sequence'],frame=r['frame'],source_GT=r['source_GT'],path=str(p.relative_to(R)),reason=r.get('review_reason','auto GT agreement')))
(R/'figures.json').write_text(json.dumps(figs,indent=2))
# Add GT overlay data to the existing offline gallery, preserving review features and original labels.
prev=HERE.parent/'additional_rivals_v41/results/review_all.html';viewer=prev.read_text();start=viewer.index('const rows=');end=viewer.index(';const reviews={}',start);enriched=[]
for r in records:
 q=dict(r);q['width']=Image.open(r['current_image']).width;q['height']=Image.open(r['current_image']).height;q['previous_image_url']=Path(r['previous_image']).as_uri();q['current_image_url']=Path(r['current_image']).as_uri();enriched.append(q)
viewer=viewer[:start]+'const rows='+json.dumps(enriched).replace('</',r'<\/')+viewer[end:]
start=viewer.index('function svg(');end=viewer.index('\nfunction filtered()',start)
js='''function svg(r,previous){let boxes=previous?[r.recent_boxes.at(-1)]:r.candidate_boxes;const gts=previous?r.previous_GT_boxes:r.current_GT_boxes;const all=boxes.concat(gts.map(g=>g.box));let lo=[Math.min(...all.map(b=>b[0])),Math.min(...all.map(b=>b[1]))],hi=[Math.max(...all.map(b=>b[2])),Math.max(...all.map(b=>b[3]))];let px=Math.max((hi[0]-lo[0])*.2,15),py=Math.max((hi[1]-lo[1])*.2,15);lo=[Math.max(0,lo[0]-px),Math.max(0,lo[1]-py)];hi=[Math.min(r.width,hi[0]+px),Math.min(r.height,hi[1]+py)];let url=previous?r.previous_image_url:r.current_image_url;const fs=Math.max(8,(hi[1]-lo[1])*.04),sw=Math.max(1,(hi[1]-lo[1])*.005);const gt=gts.map(g=>{let b=g.box,c=g.id===r.source_GT?'#286087':g.valid?'#cc7c28':'#888';return `<rect x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${c}" stroke-width="${sw}"/><text x="${b[0]+2}" y="${b[1]+fs+2}" fill="white" stroke="${c}" paint-order="stroke" stroke-width="2" font-size="${fs}">GT ${g.id}</text>`}).join('');let det=boxes.map((b,i)=>{let c=previous?'#666':r.labels[i]===1?'#177c69':r.labels[i]===0?'#c14d45':'#666';return `<rect x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${c}" stroke-width="${sw*1.4}" stroke-dasharray="${sw*5} ${sw*3}"/><text x="${b[0]+2}" y="${b[3]-3}" fill="white" stroke="${c}" paint-order="stroke" stroke-width="2" font-size="${fs}">${previous?'Observed':'C'+i}</text>`}).join('');return `<svg viewBox="${lo[0]} ${lo[1]} ${hi[0]-lo[0]} ${hi[1]-lo[1]}"><image href="${escapeHtml(url)}" width="${r.width}" height="${r.height}"/>${gt}${det}</svg>`}'''
viewer=viewer[:start]+js+viewer[end:];viewer=viewer.replace('V41 · Identity example review','V42 · GT checked examples').replace("study:'V41'","study:'V42_GT'").replace("'v41_human_reviews.json'","'v42_GT_human_reviews.json'").replace('← အနှစ်ချုပ်','← GT check report').replace('href="report_my.html"','href="report_my.html"');viewer=viewer.replace('အပြာ = အရင် observation၊ အစိမ်း = same GT proxy၊ လိမ္မော် = different GT proxy၊ မီးခိုး = unknown။','Solid အပြာ = source GT၊ solid လိမ္မော် = အခြား GT။ Dashed အစိမ်း/အနီ/မီးခိုး = same/different/unknown detection boxes။');viewer=viewer.replace('<th>GT proxy</th>','<th>Strict GT owner</th><th>Best GT / GT IoU</th>').replace('<th>IoU</th>','<th>Predicted-track IoU</th><th>Source-GT IoU</th>')
viewer=viewer.replace('<td>${escapeHtml(r.candidate_owners[i])}</td>','<td>${escapeHtml(r.candidate_owners[i])}</td><td>${escapeHtml(r.GT_check.candidates[i].best_GT)} / ${r.GT_check.candidates[i].best_IoU.toFixed(3)}</td>')
viewer=viewer.replace('<td>${r.candidate_IoUs[i].toFixed(3)}</td>','<td>${r.candidate_IoUs[i].toFixed(3)}</td><td>${(r.GT_check.candidates[i].overlaps.find(g=>g.GT===r.source_GT&&g.valid)?.IoU??0).toFixed(3)}</td>')
(R/'GT_gallery.html').write_text(viewer)
print('GT FIGURES AND285-RECORD GALLERY READY',len(figs),flush=True)
