"""Illustrative original-frame comparisons; GT is offline annotation only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib.font_manager import findfont

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
spec=importlib.util.spec_from_file_location('scene_review_inputs',ROOT/'threshold_sweep/run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
FONT=findfont('DejaVu Sans')
font=ImageFont.truetype(FONT,16);small=ImageFont.truetype(FONT,14);large=ImageFont.truetype(FONT,22)

def overlap(a,b):
    lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);area=np.maximum(hi-lo,0).prod()
    return area/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-area) if area else 0.

def panel(source,region,gt,predictions,width=430,height=340):
    x0,y0,x1,y1=region
    crop=source.crop((x0,y0,x1,y1));scale=min(width/crop.width,height/crop.height)
    resized=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.LANCZOS)
    canvas=Image.new('RGB',(width,height),'#eef3f5');dx=(width-resized.width)//2;dy=(height-resized.height)//2
    canvas.paste(resized,(dx,dy));draw=ImageDraw.Draw(canvas)
    def coords(box):return [(box[0]-x0)*scale+dx,(box[1]-y0)*scale+dy,(box[2]-x0)*scale+dx,(box[3]-y0)*scale+dy]
    for row in predictions:
        b=np.array([row[2],row[3],row[2]+row[4],row[3]+row[5]])
        center=(b[:2]+b[2:])/2
        if not (x0<=center[0]<=x1 and y0<=center[1]<=y1):continue
        p=coords(b);color='#66ff92' if overlap(gt,b)>=.5 else '#e0e0e0'
        draw.rectangle(p,outline=color,width=2)
        label=f'T{int(row[1])} {row[6]:.3f}'
        tx=max(0,min(width-125,p[0]));ty=max(0,p[1]-20)
        draw.rectangle((tx,ty,tx+125,ty+20),fill='#123343');draw.text((tx+2,ty),label,font=small,fill=color)
    draw.rectangle(coords(gt),outline='#00e3ff',width=3)
    return canvas

def main():
    details=json.loads((OUT/'scene_details.json').read_text());infos={i['name']:i for _,_,rows in c.m.datasets() for i in rows}
    examples=[];images=[];manifest={}
    for scene,obj in details.items():
        info=infos[scene];summary=obj['summary'];benchmark=summary['benchmark']
        file=ROOT/'failure_stage_diagnosis/results/observation_codes'/(scene+'.npz')
        with np.load(file) as d:base,new,ids=d['fixed010'],d['fixed013'],d['frame_gt']
        gt=np.loadtxt(info['gt'],delimiter=',',ndmin=2)
        lookup={(int(r[0]),int(r[1])):r for r in gt if r[6]!=0 and r[7]==1}
        improve=summary['common_013_delta_HOTA']>0
        mask=(base!=0)&(new==0) if improve else (base==0)&(new!=0)
        preferred=mask&(new==2) if not improve else mask
        choices=np.flatnonzero(preferred)
        if not len(choices):choices=np.flatnonzero(mask)
        if not len(choices):choices=np.flatnonzero((base==0)&(new!=0))
        if not len(choices):choices=np.flatnonzero((base!=0)&(new==0))
        if not len(choices):choices=np.flatnonzero(base!=0)
        assert len(choices)
        visible=[int(j) for j in choices if lookup[tuple(ids[j])][8]>=.5]
        j=visible[0] if visible else int(choices[0])
        frame,gid=map(int,ids[j]);record=lookup[frame,gid]
        gtbox=np.array([record[2],record[3],record[2]+record[4],record[3]+record[5]])
        image_path=Path(info['image_dir'])/f"{frame:06}{info['extension']}"
        source=Image.open(image_path).convert('RGB');w,h=source.size
        bw,bh=gtbox[2:]-gtbox[:2];cx,cy=(gtbox[:2]+gtbox[2:])/2
        rw,rh=max(4*bw,190),max(2.3*bh,190)
        region=(max(0,int(cx-rw/2)),max(0,int(cy-rh/2)),min(w,int(cx+rw/2)),min(h,int(cy+rh/2)))
        paths={v:ROOT/'threshold_sweep/results'/benchmark/'trackers'/v/'data'/(scene+'.txt') for v in ('fixed010','fixed013')}
        predictions={}
        for v,p in paths.items():
            rows=np.loadtxt(p,delimiter=',',ndmin=2)
            predictions[v]=rows[rows[:,0]==frame]
            manifest[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        canvas=Image.new('RGB',(1350,500),'white');draw=ImageDraw.Draw(canvas)
        draw.text((20,10),f'{scene} | Original frame {frame} | GT {gid}',font=large,fill='#145d70')
        statuses=['Original frame + GT','Floor 0.10: '+('MATCHED' if base[j]==0 else 'MISSED'),'Floor 0.13: '+('MATCHED' if new[j]==0 else 'MISSED')]
        panels=[panel(source,(0,0,w,h),gtbox,[]),panel(source,region,gtbox,predictions['fixed010']),panel(source,region,gtbox,predictions['fixed013'])]
        for k,(im,label) in enumerate(zip(panels,statuses)):
            x=10+k*445;draw.text((x+5,48),label,font=font,fill='#173743');canvas.paste(im,(x,78))
        draw.text((18,435),'Cyan: GT reference (offline only). Green/gray: exported tracker boxes with IDs and scores.',font=font,fill='#173743')
        draw.text((18,465),'Illustrative changed observation; this single frame does not explain the whole-scene HOTA difference.',font=small,fill='#536d78')
        target=OUT/'figures'/(scene+'.png');target.parent.mkdir(exist_ok=True)
        canvas.save(target);images.append(canvas)
        manifest[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest();manifest[str(image_path)]=hashlib.sha256(image_path.read_bytes()).hexdigest()
        examples.append(dict(benchmark=benchmark,sequence=scene,frame=frame,gt_id=gid,visibility=float(record[8]),
            baseline_matched=bool(base[j]==0),floor013_matched=bool(new[j]==0),baseline_reason_code=int(base[j]),floor013_reason_code=int(new[j]),
            image=str(target),source_image=str(image_path),selection='Prefer outcome change in direction of .13 HOTA change; for losses prefer direct score-floor loss; fall back to the opposite match/miss change, then a missed observation. Within candidates choose earliest visibility >=.5, else earliest. Illustrative, not representative.'))
    (OUT/'illustrative_frames.json').write_text(json.dumps(examples,indent=2)+'\n')
    (OUT/'figure_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    sheet=Image.new('RGB',(1000,round(len(images)/2+.5)*195),'#edf3f5')
    for j,im in enumerate(images):
        im.thumbnail((490,182),Image.Resampling.LANCZOS);sheet.paste(im,(5+(j%2)*500,5+(j//2)*195))
    sheet.save(OUT/'figures_contact_sheet.png')
    print('Saved',len(examples),'original-frame comparisons, with offline GT outcome labels.')

if __name__=='__main__':main()
