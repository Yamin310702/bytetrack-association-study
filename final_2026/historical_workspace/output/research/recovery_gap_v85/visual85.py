from pathlib import Path
import csv,json,numpy as np,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
H=Path(__file__).resolve().parent;ROOT=H.parent;read=lambda f:list(csv.DictReader(f.open()));rr=read(H/'handoff/first_handoffs_enriched.csv');p=json.loads((ROOT/'safe_recovery_enrichment_v74/results/plan.json').read_text());details=[]
for r in rr:
 inp=next(e for e in p['full_inputs'] if e['sequence']==r['scene']);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);f=int(r['frame']);g=gt[gt[:,0]==f];b=np.array([float(x) for x in r['det_box'].split(';')]);bb=g[:,2:6].copy();bb[:,2:]+=bb[:,:2];wh=np.maximum(np.minimum(b[2:],bb[:,2:])-np.maximum(b[:2],bb[:,:2]),0);inter=wh.prod(1);area=(b[2:]-b[:2]).prod();ov=inter/np.maximum(area+(bb[:,2:]-bb[:,:2]).prod(1)-inter,1e-12);valid=(g[:,6]!=0)&(g[:,7]==1);centres=(bb[:,:2]+bb[:,2:])/2;inside=((centres>b[:2])&(centres<b[2:])).all(1);mixed=valid&inside&(inter/area>=.2);intended=g[:,1]==int(r['GT']);wrong=g[:,1]==int(r['first_CLEAR_wrong_GT']);details.append(dict(scene=r['scene'],frame=f,old_ID=r['old_ID'],intended_GT=r['GT'],CLEAR_wrong_GT=r['first_CLEAR_wrong_GT'],intended_GT_IoU=float(ov[intended][0]) if intended.any() else None,wrong_GT_IoU=float(ov[wrong][0]) if wrong.any() else None,valid_GT_IoU_ge05=int(((ov>=.5)&valid).sum()),ignore_overlap_ge05=int(((ov>=.5)&~valid).sum()),valid_GT_centres_inside_with_intersection_ge20pct=int(mixed.sum())))
with (H/'handoff/crop_ambiguity.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
# One example per actual stage, first by scene/frame. No selection by model improvement.
selected=[]
for stage in ['high','low','recovery']:selected.append(sorted([r for r in rr if r['stage']==stage],key=lambda r:(r['scene'],int(r['frame'])))[0])
if len(sys.argv)>1:selected=rr[int(sys.argv[1])*3:int(sys.argv[1])*3+3]
fig,axes=plt.subplots(2,3,figsize=(10,7.2))
for j,r in enumerate(selected):
 inp=next(e for e in p['full_inputs'] if e['sequence']==r['scene']);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);ids=[int(r['GT']),int(r['first_CLEAR_wrong_GT'])];pred=np.array([float(x) for x in r['det_box'].split(';')]);frame=int(r['frame'])
 for i,f in enumerate([frame-1,frame]):
  ax=axes[i,j];im=plt.imread(Path(inp['images'])/f'{f:06d}.jpg');ax.imshow(im);boxes=[]
  for gid,color,label in [(ids[0],'#167f7b','Original GT'),(ids[1],'#c76270','Other GT')]:
   g=gt[(gt[:,0]==f)&(gt[:,1]==gid)]
   if not len(g):continue
   box=g[0,2:6].copy();box[2:]+=box[:2];boxes.append(box);ax.add_patch(Rectangle(box[:2],*(box[2:]-box[:2]),fill=False,edgecolor=color,linewidth=1.8,label=f'{label} {gid}'))
  if i==1:boxes.append(pred);ax.add_patch(Rectangle(pred[:2],*(pred[2:]-pred[:2]),fill=False,linestyle='--',edgecolor='#d99035',linewidth=2,label=f'Chosen track {r["old_ID"]}'))
  z=np.array(boxes);mn=z[:,:2].min(0);mx=z[:,2:].max(0);pad=(mx[1]-mn[1])*.15;ax.set_xlim(max(0,mn[0]-pad),min(im.shape[1],mx[0]+pad));ax.set_ylim(min(im.shape[0],mx[1]+pad),max(0,mn[1]-pad));ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'Scene {r["scene"][6:8]} / {r["stage"]} / frame {f}',fontsize=10)
  if i==1:ax.legend(loc='lower center',fontsize=7,framealpha=.95)
fig.suptitle('First CLEAR-confirmed handoff: nearby GT boxes overlap; conservative crop owner is unknown',fontsize=12);fig.tight_layout();fig.savefig(H/('handoff/first_frames.png' if len(sys.argv)==1 else 'handoff/all9_part'+sys.argv[1]+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
print(details)
