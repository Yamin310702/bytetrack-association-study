import config as s
import json,csv,os
os.environ['MPLCONFIGDIR']='/private/tmp/association_cases_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

def main():
 candidates=[];counts=[];datasets={}
 for phase in ['validation','evaluation']:
  rows=list(csv.DictReader((s.OUT/'tracking'/phase/'CLEAR_matches.csv').open()));maps={arm:{(r['sequence'],int(r['frame']),int(r['gt_id'])):r for r in rows if r['variant']==f's20261201_r640_{arm}'} for arm in ['IoU','Learned']};sets={arm:{k for k,r in m.items() if r['IDSW']=='True'} for arm,m in maps.items()};counts.append(dict(phase=phase,IoU_switches=len(sets['IoU']),Learned_firstseed_switches=len(sets['Learned']),shared_event_keys=len(sets['IoU']&sets['Learned']),flagged_only_IoU=len(sets['IoU']-sets['Learned']),flagged_only_Learned=len(sets['Learned']-sets['IoU'])))
  for scene,info in s.split(phase).items():
   gt=np.loadtxt(s.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);mot={arm:np.loadtxt(s.OUT/'tracking'/phase/'MOT17/trackers'/f's20261201_r640_{arm}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2) for arm in ['IoU','Learned']};datasets[(phase,scene)]=(gt,mot,info)
   keys=sorted(k for k in maps['IoU'].keys()&maps['Learned'].keys() if k[0]==scene)
   for key in keys:
    _,f,gid=key;prev=(scene,f-1,gid)
    if f<=1 or any(prev not in maps[a] for a in maps):continue
    a=maps['IoU'][key];b=maps['Learned'][key];kind='IoU_only_switch' if a['IDSW']=='True' and b['IDSW']=='False' else ('Learned_only_switch' if b['IDSW']=='True' and a['IDSW']=='False' else None)
    if kind is None:continue
    original=info['first_original_frame']+f-1;gr=gt[(gt[:,0]==original)&(gt[:,1]==gid)]
    if len(gr)!=1 or gr[0,8]<.3:continue
    candidates.append(dict(phase=phase,scene=scene,frame=f,original_frame=original,GT_id=gid,kind=kind,old_IoU=int(maps['IoU'][prev]['track_id']),new_IoU=int(a['track_id']),old_Learned=int(maps['Learned'][prev]['track_id']),new_Learned=int(b['track_id'])))
 chosen=[]
 for phase,kind in [('validation','IoU_only_switch'),('evaluation','IoU_only_switch'),('validation','Learned_only_switch')]:
  pool=sorted([r for r in candidates if r['phase']==phase and r['kind']==kind],key=lambda r:(r['scene'],r['frame'],r['GT_id']))
  if pool:chosen.append(dict(pool[0],case=f'C{len(chosen)+1}'))
 for c in chosen:
  gt,mot,info=datasets[(c['phase'],c['scene'])];f=c['frame'];fig,axes=plt.subplots(2,2,figsize=(10,8))
  for row,arm in enumerate(['IoU','Learned']):
   for col,ff in enumerate([f-1,f]):
    original=info['first_original_frame']+ff-1;image=plt.imread(s.DATA/c['scene']/'img1'/f'{original:06d}.jpg');gr=gt[(gt[:,0]==original)&(gt[:,1]==c['GT_id'])][0];gb=np.r_[gr[2:4],gr[2:4]+gr[4:6]];tid=c[('old_' if col==0 else 'new_')+arm];a=mot[arm][(mot[arm][:,0]==ff)&(mot[arm][:,1]==tid)][0];box=np.r_[a[2:4],a[2:4]+a[4:6]];ax=axes[row,col];ax.imshow(image);ax.add_patch(Rectangle(gb[:2],*(gb[2:]-gb[:2]),fill=False,color='#13a77b',lw=2,label=f'GT{c["GT_id"]}'));ax.add_patch(Rectangle(box[:2],*(box[2:]-box[:2]),fill=False,color='#c45879',lw=2,label=f'T{tid}'));lo=np.minimum(gb[:2],box[:2])-80;hi=np.maximum(gb[2:],box[2:])+80;ax.set_xlim(max(0,lo[0]),min(image.shape[1],hi[0]));ax.set_ylim(min(image.shape[0],hi[1]),max(0,lo[1]));ax.set_title(f'{arm} | original frame{original} | local T{tid}');ax.axis('off');ax.legend(fontsize=8,loc='lower left')
  fig.suptitle(f'{c["case"]} | {c["scene"]} | {c["kind"]}\nIndependent full rollouts; GT only for offline illustration; fixed first seed');fig.tight_layout();fig.savefig(s.OUT/f'{c["case"]}.png',dpi=150);plt.close(fig)
 s.save(s.OUT/'switch_case_counts.json',counts);s.save(s.OUT/'cases.json',chosen);print('ACTUAL SWITCH CASES',chosen)
if __name__=='__main__':main()
