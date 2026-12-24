"""Deterministic TRAIN examples only; visualization does not select model settings."""
import common117 as c
import pickle,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
p=c.verify();rows=pickle.load((c.OUT/'new_views.pkl').open('rb'));negs={}
for r in rows:
 if r['stratum']=='overlap_hard_negative':negs.setdefault((r['scene'],r['frame'],int(r['current'][-1])),[]).append(r)
pos=[r for r in rows if r['stratum']=='overlap_positive' and (r['slot_labels'][r['memory']>=0]==1).all() and (r['scene'],r['frame'],int(r['current'][-1])) in negs];assert pos
r=min(pos,key=lambda z:hashlib.sha256(z['case'].encode()).digest());n=min(negs[r['scene'],r['frame'],int(r['current'][-1])],key=lambda z:hashlib.sha256(z['case'].encode()).digest());vectors,starts,desc=c.parent.library();ent=next(x for x in desc if x['scene']==r['scene']);inp=next(x for x in c.parent.inputs() if x['sequence']==r['scene']);owners=np.load(c.OUT/'observation_labels.npz')['owners'];indices=list(r['current'])+list(r['memory'][r['memory']>=0][:2])+list(n['memory'][n['memory']>=0][:2]);titles=['Target previous','Target now','Same-person memory 1','Same-person memory 2','Hard negative memory 1','Hard negative memory 2'];fig,axs=plt.subplots(1,6,figsize=(12,3.5));refs=[]
for ax,idx,title in zip(axs,indices,titles):
 local=int(idx-starts[r['scene']]);f=int(np.searchsorted(ent['off'],local,side='right'));k=int(local-ent['off'][f-1]);path=c.Path(inp['images'])/f'{f:06d}.jpg'
 if not path.exists():path=c.Path(inp['images'])/f'{f:08d}.jpg'
 im=Image.open(path);bb=ent['boxes'][local,:4];wh=bb[2:]-bb[:2];crop=(max(0,int(bb[0]-.05*wh[0])),max(0,int(bb[1]-.01*wh[1])),min(im.width,int(bb[2]+.05*wh[0])),min(im.height,int(bb[3]+.01*wh[1])));ax.imshow(im.crop(crop));ax.set_title(title+f'\nf{f} / GT{int(owners[idx])}',fontsize=9);ax.axis('off');refs.append(dict(index=int(idx),frame=f,det_index=k,GT=int(owners[idx]),image=str(path)))
fig.suptitle(r['scene']+f' / query f{r["frame"]}: actual consecutive targets and strictly past memory',fontsize=11);fig.tight_layout();out=c.OUT/'figures';out.mkdir(exist_ok=True);fig.savefig(out/'training_examples.png',dpi=180);plt.close(fig);c.save(c.OUT/'gallery_example.json',dict(positive_case=r['case'],negative_case=n['case'],target_overlaps=r['target_overlaps'],source_same_person_slot_labels=r['slot_labels'].tolist(),source_negative_slot_labels=n['slot_labels'].tolist(),references=refs,training_only=True,selection='Deterministic hash before tracking outcomes; not used for setting selection.'))
