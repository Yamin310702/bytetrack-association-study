import config as s
import json,gzip,numpy as np,os
os.environ['MPLCONFIGDIR']='/private/tmp/rollout_data_example_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def main():
 candidates=[]
 for r in json.loads((s.OUT/'extra_inventory.json').read_text()):
  with gzip.open((s.OUT/r['path']).with_suffix('.audit.json.gz'),'rt') as h:audits=json.load(h)
  info=s.split('train')[r['scene']];gt=np.loadtxt(s.DATA/r['scene']/'gt/gt.txt',delimiter=',',ndmin=2)
  for i,a in enumerate(audits):
   if a['chosen_owner'] in (None,a['source_GT']) or 1 not in a['labels']:continue
   original=info['first_original_frame']+a['frame']-1;row=gt[(gt[:,0]==original)&(gt[:,1]==a['source_GT'])]
   if len(row)==1 and row[0,8]>=.3:candidates.append((r['scene'],a['frame'],a['generator'],i,r,a,row[0]))
 if not candidates:return
 _,_,_,index,r,a,g=sorted(candidates,key=lambda x:x[:4])[0];scene=r['scene'];info=s.split('train')[scene];fig,axes=plt.subplots(1,2,figsize=(10,5));gf=info['first_original_frame']+a['gallery_frame']-1;original=info['first_original_frame']+a['frame']-1
 for ax,f in zip(axes,[gf,original]):ax.imshow(plt.imread(s.DATA/scene/'img1'/f'{f:06d}.jpg'));ax.axis('off')
 b=np.array(a['gallery_box']);axes[0].add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,color='#169799',lw=2));axes[0].set_xlim(max(0,b[0]-60),b[2]+60);axes[0].set_ylim(b[3]+60,max(0,b[1]-60));axes[0].set_title(f'Past high-score observation\nframe{gf} | anchor GT{a["source_GT"]}')
 bounds=[]
 for j,(b0,label) in enumerate(zip(a['candidate_boxes'],a['labels'])):
  b=np.array(b0);color='#19a67c' if label==1 else ('#d69032' if label==0 else '#888888');axes[1].add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,color=color,lw=2,label='Same person' if label==1 else ('Other GT owner (IoU rule)' if label==0 else 'Unknown')));bounds.extend([b[:2],b[2:]])
 z=np.load(s.cache_path('train',scene));lo,hi=z['offsets'][a['frame']-1:a['frame']+1];chosen=z['boxes'][lo:hi][a['chosen_index'],:4];axes[1].add_patch(Rectangle(chosen[:2],*(chosen[2:]-chosen[:2]),fill=False,color='#c24f76',lw=3,ls='--',label='Selected other GT owner'));bounds=np.array(bounds);low=bounds.min(0)-80;high=bounds.max(0)+80;axes[1].set_xlim(max(0,low[0]),high[0]);axes[1].set_ylim(high[1],max(0,low[1]));axes[1].set_title(f'Current frame{original} | {a["generator"]} generator');handles,names=axes[1].get_legend_handles_labels();unique=dict(zip(names,handles));axes[1].legend(unique.values(),unique.keys(),fontsize=7,loc='lower left');fig.suptitle('TRAINING DATA | Operational GT-IoU labels, not manual identity adjudication');fig.tight_layout();fig.savefig(s.OUT/'training_example.png',dpi=150);plt.close(fig);s.save(s.OUT/'training_example.json',dict(scene=scene,query_index=index,frame=a['frame'],generator=a['generator'],source_GT=a['source_GT'],chosen_owner=a['chosen_owner'],extra_file=r['path'],illustration='earliest eligible training-only knownwrong selection with positive candidate,visibility>=.3;not a new-model result'));print('TRAINING EXAMPLE GENERATED')
if __name__=='__main__':main()
