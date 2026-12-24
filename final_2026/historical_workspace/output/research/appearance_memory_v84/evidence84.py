"""Posthoc illustrations, first changed recovery per category; no tuning."""
import bootstrap84 as c
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
read=lambda p:list(csv.DictReader(p.open()))
def main():
 p=c.verify();parent=c.b.c.verify();changes=read(c.OUT/'changed_recovery_cases.csv') if (c.OUT/'changed_recovery_cases.csv').exists() else [];eps=read(c.OUT/'occlusion_episodes.csv');chosen=[]
 for category in ['improved','regressed']:
  matches=[r for r in changes if r['method']=='memory8_s20261201' and r['change']==category]
  if matches:chosen.append(sorted(matches,key=lambda r:(r['scene'],int(r['return_frame']),int(r['GT'])))[0])
 if not chosen:
  r=next(r for r in eps if r['method']=='memory8_s20261201' and r['old_ID']!='');chosen=[dict(method=r['method'],episode=r['episode'],scene=r['scene'],GT=r['GT'],change='first_anchored_example')]
 metadata=[]
 for n,case in enumerate(chosen):
  seq=case['scene'];gid=int(case['GT']);e=next(e for e in parent['full_inputs'] if e['sequence']==seq);gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);rr=gt[gt[:,1]==gid];a=next(r for r in eps if r['method']=='V82' and r['episode']==case['episode']);b=next(r for r in eps if r['method']==case['method'] and r['episode']==case['episode']);last=int(b['first_return_match']) if b['first_return_match'] else int(b['return_frame'])+4;frames=[int(a['anchor_frame']),int(b['low_end']),last];f,axes=plt.subplots(2,3,figsize=(8,6))
  for i,(method,r) in enumerate([('V82',a),(case['method'],b)]):
   pred=np.loadtxt(c.OUT/'tracking/validation/MOT17/trackers'/method/'data'/f'{seq}.txt',delimiter=',',ndmin=2);pred[:,0]+=p['boundaries'][seq];old=int(r['old_ID'])
   for j,frame in enumerate(frames):
    ax=axes[i,j];im=plt.imread(c.Path(e['images'])/f'{frame:06d}.jpg');ax.imshow(im);g=rr[rr[:,0]==frame][0];x,y,w,h=g[2:6];left=max(0,x-w*1.2);right=min(im.shape[1],x+w*2.2);top=max(0,y-h*.35);bottom=min(im.shape[0],y+h*1.3)
    ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='#19a851',linestyle='--',linewidth=2));ax.text(x,y+h,f'GT {gid}',color='white',backgroundcolor='#198441',fontsize=8,clip_on=True)
    for z in pred[pred[:,0]==frame]:
     xx,yy,ww,hh=z[2:6]
     if xx+ww<left or xx>right or yy+hh<top or yy>bottom:continue
     color='#008b8a' if int(z[1])==old else '#cd594c';ax.add_patch(Rectangle((xx,yy),ww,hh,fill=False,edgecolor=color,linewidth=1.5));ax.text(xx,yy,f'ID {int(z[1])}',color='white',backgroundcolor=color,fontsize=8,clip_on=True)
    ax.set_xlim(left,right);ax.set_ylim(bottom,top);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'{method.replace("_s20261201", "")}: frame {frame}\n'+(['Before low visibility','Last low-visibility frame','Return evaluation'][j]),fontsize=9)
    if j==0:ax.set_ylabel(f'Own old ID: {old}\n{r["category"]}',fontsize=9)
  f.suptitle(f'Scene {seq[6:8]} / GT {gid} / {case["change"]} | dashed green GT; teal own old ID',fontsize=12);f.tight_layout();name=f'recovery_example_{n+1}.png';f.savefig(c.OUT/name,dpi=170,bbox_inches='tight');plt.close(f);metadata.append(dict(**case,image=name,frames=frames,selection='First seed1 example sorted scene,return,GT in each improved/regressed category; not selected by visual attractiveness',V82=a['category'],memory8=b['category']))
 c.save(c.OUT/'visual_examples.json',metadata)
if __name__=='__main__':main()
