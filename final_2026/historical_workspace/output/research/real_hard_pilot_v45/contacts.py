from pathlib import Path
import json,math
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent;R=HERE/'results';rr=json.loads((HERE.parent/'allframe_hard_mining_v44/results/review_records.json').read_text())
for page in range(4):
 canvas=Image.new('RGB',(1200,1000),'#faf9f5');draw=ImageDraw.Draw(canvas)
 for j,r in enumerate(rr[page*8:(page+1)*8]):
  left=(j%2)*600;top=(j//2)*250;draw.text((left+8,top+5),f'{page*8+j}: {r["sequence"]} f{r["frame"]} GT{r["source_GT"]} {r["kind"]}',fill='#203744')
  for panel,(path,bb) in enumerate([(r['previous_image'],[r['recent_boxes'][-1]]),(r['current_image'],r['candidate_boxes'])]):
   im=Image.open(path).convert('RGB');x=max(0,min(b[0] for b in bb)-20);y=max(0,min(b[1] for b in bb)-20);x2=min(im.width,max(b[2] for b in bb)+20);y2=min(im.height,max(b[3] for b in bb)+20);crop=im.crop((int(x),int(y),int(x2),int(y2)));dd=ImageDraw.Draw(crop)
   for k,b in enumerate(bb):
    col='#286087' if panel==0 else '#177f6a' if r['labels'][k]==1 else '#c24d45';dd.rectangle((b[0]-x,b[1]-y,b[2]-x,b[3]-y),outline=col,width=2)
   crop.thumbnail((280,205));canvas.paste(crop,(left+panel*295+8,top+30))
 canvas.save(R/f'contact_{page}.png')
print('4 CONTACT SHEETS FOR32CONTEXTS')
