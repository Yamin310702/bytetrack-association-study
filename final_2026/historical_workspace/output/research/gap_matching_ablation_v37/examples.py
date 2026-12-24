import common as c
import csv,json,gzip
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def main():
 plan=c.verify();labels=list(csv.DictReader((c.OUT/'recovery_labels.csv').open()));hits={}
 for r in csv.DictReader((c.OUT/'tracking/validation/CLEAR_matches.csv').open()):
  if r['variant'] in ['g01_V31_s20261201','g08_V31_s20261201']:hits[r['variant'],r['sequence'],int(r['frame']),int(r['gt_id'])]=int(r['track_id'])
 common=[r for r in labels if r['variant']=='g08_V31_s20261201' and r['new_long_gap']=='True'];wrong=[r for r in common if r['label']=='different_GT'];good=[r for r in common if r['label']=='same_GT' and ('g01_V31_s20261201',r['sequence'],int(r['frame']),int(r['current_detection_GT'])) not in hits];cases=[]
 for name,rr in [('wrong_long_gap',wrong),('useful_long_gap',good)]:
  if not rr:continue
  rr.sort(key=lambda r:(r['sequence'],int(r['frame']),int(r['track_id'])));case=dict(rr[0],kind=name);seq=case['sequence'];f=int(case['frame']);tid=int(case['track_id']);src=int(case['source_GT']);dst=int(case['current_detection_GT']);info=next(r for r in plan['inputs'] if r['sequence']==seq)
  with gzip.open(c.OUT/'recovery_events'/case['variant']/f'{seq}.json.gz','rt') as h:event=next(r for r in json.load(h) if r['frame']==f and r['track_id']==tid)
  
  if name=='useful_long_gap':assert hits.get(('g08_V31_s20261201',seq,f,dst))==tid
  frames=[event['past'][-1]['frame'],f,min(info['info']['validation_frames'],f+1)];gt=np.loadtxt(info['GT'],delimiter=',',ndmin=2);b=gt[:,2:6].copy();b[:,2:]+=b[:,:2];valid=(gt[:,6]!=0)&(gt[:,7]==1);roi=[]
  for ff in frames:roi.extend(b[(gt[:,0]==ff)&valid&np.isin(gt[:,1],[src,dst])].tolist())
  a=np.asarray(roi);pad=70;x1=max(0,int(a[:,0].min())-pad);y1=max(0,int(a[:,1].min())-pad);x2=min(info['info']['width'],int(a[:,2].max())+pad);y2=min(info['info']['height'],int(a[:,3].max())+pad);fig,axes=plt.subplots(2,3,figsize=(14,8));title='GT-IoU owner disagreement after widening scope (overlapping people)' if name.startswith('wrong') else 'Useful recovery absent with original gap1';fig.suptitle(f'{title} — {seq}; seed20261201\nBlue = source GT; purple = other GT; green = CLEAR GT match; red = IoU-owner mismatch (not semantic proof). Track IDs are local.',fontsize=10)
  for row,variant in enumerate(['g01_V31_s20261201','g08_V31_s20261201']):
   outputs=np.loadtxt(c.OUT/'tracking/validation/MOT17/trackers'/variant/'data'/f'{seq}.txt',delimiter=',',ndmin=2);outputs[:,4:6]+=outputs[:,2:4]
   for col,ff in enumerate(frames):
    original=info['info']['first_original_frame']+ff-1;path=c.Path.home()/'Downloads/MOT17/train'/seq/'img1'/f'{original:06d}.jpg';image=cv2.imread(str(path));assert image is not None;ax=axes[row,col];ax.imshow(cv2.cvtColor(image[y1:y2,x1:x2],cv2.COLOR_BGR2RGB),extent=(x1,x2,y2,y1));ax.set_title(f'gap{1 if row==0 else 8} | relative {ff} / original {original}',fontsize=10);ax.axis('off');ax.set_anchor('N')
    for identity in sorted({src,dst}):
     for box in b[(gt[:,0]==ff)&(gt[:,1]==identity)&valid]:
      color='#00a8ff' if identity==src else '#bb66ee';ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor=color,lw=2));ax.text(box[0],box[1]-4,f'GT{identity}',color='white',fontsize=8,bbox=dict(facecolor=color,alpha=.85,pad=1))
    targets={hits.get((variant,seq,ff,identity)) for identity in {src,dst}}
    for pred in outputs[outputs[:,0]==ff]:
     q=int(pred[1]);highlight=q in targets or (row==1 and q==tid)
     if not highlight:continue
     box=pred[2:6];bad=row==1 and q==tid and name.startswith('wrong') and ff>=f;color='#ff5263' if bad else '#2ecc71';ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor=color,lw=2));ax.text(box[0],box[1]+14,f'T{q}',color='white',fontsize=8,bbox=dict(facecolor=color,alpha=.8,pad=1))
    if ff==f and row==1:
     box=np.array(event['box']);ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor='#f5b041',lw=1,ls='--'));ax.text(box[0],box[3]+8,f'recovery score {event["score"]:.3f}',color='#f5b041',fontsize=8,bbox=dict(facecolor='black',alpha=.65,pad=1))
    ax.set_xlim(x1,x2);ax.set_ylim(y2,y1)
  fig.tight_layout(rect=(0,0,1,.91));dest=c.OUT/f'{name}.png';fig.savefig(dest,dpi=150);plt.close(fig);case.update(image=dest.name,display_frames=frames,source_last_seen=event['past'][-1]['frame'],current_box=event['box']);cases.append(case)
 c.save(c.OUT/'examples.json',cases);print('GAP EXAMPLES',len(cases))
if __name__=='__main__':main()
