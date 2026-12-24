"""Baseline diagnostic: detector-overlap proxy hit and miss; not intervention outcomes."""
import common86 as a
import numpy as np,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from assignment import iou_matrix

def main():
 p=a.verify();parent=a.c.b.c.verify();rr=list(csv.DictReader((a.ROOT/'recovery_gap_v85/handoff/first_handoffs_enriched.csv').open()));selected=[next(r for r in rr if r['scene']=='MOT17-05-FRCNN' and r['frame']==str(f)) for f in [426,776]];fig,axes=plt.subplots(1,2,figsize=(8.8,4.4))
 for ax,r in zip(axes,selected):
  inp=next(e for e in parent['full_inputs'] if e['sequence']==r['scene']);f=int(r['frame']);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]==f];z=np.load(next(x['path'] for x in p['data'] if x['scene']==r['scene']));lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];k=int(r['det_index']);box=d[k,:4];im=plt.imread(a.c.Path(inp['images'])/f'{f:06d}.jpg');ax.imshow(im);maxov=iou_matrix(d[[k],:4],d[:,:4])[0];maxov[k]=0
  for gid,col,lab in [(int(r['GT']),'#16817c','OriginalGT'),(int(r['first_CLEAR_wrong_GT']),'#c56774','OtherGT')]:
   g=gt[gt[:,1]==gid][0];b=g[2:6].copy();b[2:]+=b[:2];ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,edgecolor=col,linewidth=2,label=f'{lab} {gid}'))
  ax.add_patch(Rectangle(box[:2],*(box[2:]-box[:2]),fill=False,edgecolor='#dc963b',linestyle='--',linewidth=2,label='Chosen detection'))
  for j in np.flatnonzero(maxov>.05):
   b=d[j,:4];ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,edgecolor='#6484b9',linewidth=1))
  pad=(box[3]-box[1])*.3;ax.set_xlim(max(0,box[0]-pad),min(im.shape[1],box[2]+pad));ax.set_ylim(min(im.shape[0],box[3]+pad),max(0,box[1]-pad));ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'Baseline frame {f}: '+('BLOCK' if maxov.max()>.3 else 'MISS')+f'\nmax detection IoU={maxov.max():.3f}',fontsize=11);ax.legend(loc='lower center',fontsize=8)
 fig.suptitle('GT ambiguity can remain even when other detected boxes barely overlap',fontsize=12);fig.tight_layout();fig.savefig(a.OUT/'proxy_hit_miss.png',dpi=180,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
