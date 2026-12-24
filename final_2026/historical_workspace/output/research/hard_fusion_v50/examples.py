import common as c
import json,numpy as np,os
os.environ['MPLCONFIGDIR']=str(c.HERE/'.mplconfig');os.environ['XDG_CACHE_HOME']=str(c.HERE/'.cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
p=c.prepare();cases=[r for r in json.loads((c.OUT/'hard_audit.json').read_text()) if r['kind']=='wrong_person'];manifest=[]
for i,r in enumerate(cases[:2],1):
 e=next(e for e in p['inputs'] if e['sequence']==r['scene']);path=c.Path(e['images'])/f'{r["original_frame"]:06d}.jpg';im=np.asarray(Image.open(path));boxes=np.asarray(r['candidate_boxes']);left,top=np.maximum(boxes[:,:2].min(0)-70,0);right,bottom=np.minimum(boxes[:,2:].max(0)+70,[im.shape[1],im.shape[0]])
 fig,ax=plt.subplots(figsize=(9,7));ax.imshow(im)
 for box,owner,label in zip(boxes,r['candidate_owners'],r['labels']):
  x,y,x2,y2=box;color='#12a88a' if label==1 else '#c33f69';ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,lw=3,color=color));ax.text(x,y-5,f'GT {owner}: '+('correct candidate' if label==1 else 'selected wrong candidate' if owner==r['selected_owner'] else 'other person'),color='white',bbox=dict(facecolor=color,alpha=.9,pad=3),fontsize=10)
 ax.set_xlim(left,right);ax.set_ylim(bottom,top);ax.axis('off');ax.set_title(f'Training-only hard example: {r["scene"]}, frame {r["original_frame"]}\nSource GT {r["source_GT"]}; selected GT {r["selected_owner"]}',fontsize=14);fig.text(.04,.025,'Frozen V49 collection policy; conservative GT ownership labels. This is a failure example, not a repaired result.',fontsize=9);fig.tight_layout(rect=[0,.05,1,1]);dest=c.OUT/f'hard_example_{i}.png';fig.savefig(dest,dpi=150);plt.close(fig);manifest.append(dict(path=dest.name,case=r))
c.save(c.OUT/'examples.json',manifest);print('EXAMPLES COMPLETE',len(manifest))
