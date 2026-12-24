"""Exact research overlays from archived predictions; no new inference or synthetic imagery."""
from pathlib import Path
import sys,json,csv,gzip,subprocess,shutil
import numpy as np,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';SOURCE=HERE.parent/'independent_dancetrack_v35/results';sys.path.insert(0,str(HERE));from audit import iou
METHOD='V31_rollout_data_s20261201'
TITLES={'joint_nonpositive_match_reward':'Target match reward is nonpositive','tentative_birth_waits_confirmation':'New high-score box waits for confirmation','selected_other_GT_detection':'Source track updates with another GT detection','motion_IoU_gate_excludes_target':'Target box fails the predicted-box IoU gate','covering_output_CLEAR_competition':'Covering output is assigned to another GT','low_score_gap_scope_excludes_source':'Low-score box is excluded after a longer gap','V31_recovers_baseline_miss':'V31 recovers an observation missed by baseline','V31_identity_switch':'The same GT receives a different track ID'}
def main():
 summary=json.loads((OUT/'summary.json').read_text());mechanisms=list(csv.DictReader((OUT/'deep_loss_mechanisms.csv').open()));events=list(csv.DictReader((OUT/'events.csv').open()));switches=list(csv.DictReader((OUT/'IDSW_context.csv').open()));cases=[]
 preferences=[('joint_nonpositive_match_reward','dancetrack0090'),('tentative_birth_waits_confirmation','dancetrack0081'),('selected_other_GT_detection','dancetrack0047'),('motion_IoU_gate_excludes_target','dancetrack0081'),('covering_output_CLEAR_competition','dancetrack0081'),('low_score_gap_scope_excludes_source','dancetrack0090')]
 for category,preferred in preferences:
  rr=[r for r in mechanisms if r['category']==category];rr.sort(key=lambda r:(r['sequence']!=preferred,r['sequence'],int(r['frame']),int(r['gt_id'])))
  if rr:cases.append(dict(rr[0],case_id=f'C{len(cases)+1}',kind=category))
 rr=[r for r in events if r['type']=='gain' and int(r['seed'])==summary['deep_seed'] and r['sequence']=='dancetrack0090'];rr.sort(key=lambda r:(int(r['frame']),int(r['gt_id'])))
 if rr:cases.append(dict(rr[0],case_id=f'C{len(cases)+1}',kind='V31_recovers_baseline_miss'))
 rr=[r for r in switches if r['method']==METHOD and r['sequence']=='dancetrack0047'];rr.sort(key=lambda r:(int(r['frame']),int(r['gt_id'])))
 if rr:cases.append(dict(rr[0],case_id=f'C{len(cases)+1}',kind='V31_identity_switch'))
 plan=json.loads((SOURCE/'holdout_plan.json').read_text());infos={r['sequence']:r for r in json.loads((SOURCE/'readiness.json').read_text())['sequences']};resources={};(OUT/'examples').mkdir(exist_ok=True)
 def resource(seq):
  if seq not in resources:
   z=np.load(OUT/'ledger'/f'{seq}.npz');g=z['GT'];boxes=g[:,2:6].copy();boxes[:,2:]+=boxes[:,:2];outs={}
   for m in ['IoU_KF',METHOD]:
    a=np.loadtxt(SOURCE/'trackers'/m/'data'/f'{seq}.txt',delimiter=',',ndmin=2);a[:,4:6]+=a[:,2:4];outs[m]=a
   resources[seq]=(z,g,boxes,outs,np.load(SOURCE/'cache'/f'{seq}.npz'))
  return resources[seq]
 def image_path(seq,f):return Path(plan['local_dataset_root'])/'val'/seq/'img1'/f'{f:08d}.jpg'
 for case in cases:
  seq=case['sequence'];f=int(case['frame']);gid=int(case['gt_id']);z,g,gb,outs,cache=resource(seq);info=infos[seq];before=int(case.get('previous_frame') or case.get('source_last_seen') or max(1,f-1));frames=[max(1,before),f,min(info['frames'],f+1)];chosen=case.get('chosen_GT','');other=int(chosen) if chosen not in ['',None] else None;roi=[]
  for ff in frames:
   ix=np.flatnonzero((g[:,0]==ff)&((g[:,1]==gid)|(g[:,1]==other if other is not None else False)));roi.extend(gb[ix].tolist())
  a=np.asarray(roi);margin=70;x1=max(0,int(a[:,0].min())-margin);y1=max(0,int(a[:,1].min())-margin);x2=min(info['width'],int(a[:,2].max())+margin);y2=min(info['height'],int(a[:,3].max())+margin);fig,axes=plt.subplots(2,3,figsize=(14,8));fig.suptitle(f"{case['case_id']} — {seq}, GT {gid}: {TITLES[case['kind']]}\nBlue = target GT | Orange dashed = cached box with GT IoU >=0.5 | Green = target CLEAR match | Red = other/selected output",fontsize=11)
  for col,ff in enumerate(frames):
   image=cv2.imread(str(image_path(seq,ff)));ix=np.flatnonzero(g[:,0]==ff);target=ix[g[ix,1]==gid];lo,hi=cache['offsets'][ff-1:ff+1];d=cache['boxes'][lo:hi];cov=(iou(gb[target],d[:,:4])>=.5).any(0) if len(target) else np.zeros(len(d),bool)
   for row,m in enumerate(['IoU_KF',METHOD]):
    ax=axes[row,col];ax.imshow(cv2.cvtColor(image[y1:y2,x1:x2],cv2.COLOR_BGR2RGB),extent=(x1,x2,y2,y1));hit_tid=int(z[m+'_track'][target[0]]) if len(target) else -1;title=('Baseline' if row==0 else 'V31')+f' | frame {ff} | '+('GT absent' if not len(target) else ('matched' if hit_tid>=0 else 'FN'));ax.set_title(title,fontsize=10);ax.axis('off')
    for k in ix:
     if int(g[k,1]) not in [gid,other]:continue
     box=gb[k];color='#00a8ff' if int(g[k,1])==gid else '#cccccc';ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor=color,lw=2));ax.text(box[0],box[1]-4,f'GT {int(g[k,1])}',color='white',fontsize=9,bbox=dict(facecolor=color,alpha=.85,pad=1))
    for k in np.flatnonzero(cov):
     box=d[k,:4];ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor='#f5b041',lw=1.1,ls='--'));ax.text(box[0],box[3]+8,f'D{k} {d[k,4]:.2f}',color='#f5b041',fontsize=8,bbox=dict(facecolor='black',alpha=.6,pad=1))
    o=outs[m];o=o[o[:,0]==ff];owners={int(z[m+'_track'][k]):int(g[k,1]) for k in ix if z[m+'_track'][k]>=0}
    for pred in o:
     tid=int(pred[1]);box=pred[2:6];cover=bool(len(target) and iou(gb[target],box[None])[0,0]>=.5);highlight=tid==hit_tid or cover or (row==1 and str(tid)==case.get('source_track',''))
     if not highlight:continue
     color='#2ecc71' if tid==hit_tid else '#ff5263';ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor=color,lw=2));owner=owners.get(tid);ax.text(box[0],box[1]+14,f'T{tid} -> '+(f'G{owner}' if owner is not None else 'unmatched'),color='white',fontsize=8,bbox=dict(facecolor=color,alpha=.85,pad=1))
    ax.set_xlim(x1,x2);ax.set_ylim(y2,y1);ax.set_anchor('N')
  fig.tight_layout(rect=(0,0,1,.9));dest=OUT/'examples'/f"{case['case_id']}.png";fig.savefig(dest,dpi=150);plt.close(fig);case['image']=str(dest.relative_to(OUT));case['display_frames']=frames;print('FIGURE',case['case_id'],seq,f,gid,flush=True)
 # Two short archive replays: wrong-person update and low-gap scope, fixed central examples.
 for case in [c for c in cases if c['kind'] in ['selected_other_GT_detection','low_score_gap_scope_excludes_source']]:
  seq=case['sequence'];f=int(case['frame']);gid=int(case['gt_id']);info=infos[seq];z,g,gb,outs,cache=resource(seq);start=max(1,f-20);end=min(info['frames'],f+39);raw=OUT/'examples'/f"{case['case_id']}_raw.mp4";writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],(1280,420));assert writer.isOpened()
  for ff in range(start,end+1):
   original=cv2.imread(str(image_path(seq,ff)));ix=np.flatnonzero(g[:,0]==ff);target=ix[g[ix,1]==gid];panels=[]
   for m,label in [('IoU_KF','BASELINE'),(METHOD,'V31')]:
    im=original.copy();hit=int(z[m+'_track'][target[0]]) if len(target) else -1
    for pred in outs[m][outs[m][:,0]==ff]:
     tid=int(pred[1]);box=pred[2:6].astype(int);color=(90,210,90) if tid==hit else (120,120,120);cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),color,2);cv2.putText(im,f'T{tid}',(box[0],max(20,box[1])),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
    for k in target:
     box=gb[k].astype(int);cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),(255,180,0),3);cv2.putText(im,f'GT{gid}',(box[0],max(25,box[1]-15)),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,180,0),2)
    h,w=im.shape[:2];scale=min(640/w,360/h);res=cv2.resize(im,(round(w*scale),round(h*scale)));canvas=np.full((420,640,3),24,np.uint8);left=(640-res.shape[1])//2;canvas[55:55+res.shape[0],left:left+res.shape[1]]=res;cv2.putText(canvas,f'{label} frame {ff} / GT{gid}: '+('ABSENT' if not len(target) else ('MATCHED' if hit>=0 else 'FN')),(12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),2);panels.append(canvas)
   writer.write(np.hstack(panels))
  writer.release();dest=OUT/'examples'/f"{case['case_id']}.mp4";ffmpeg=shutil.which('ffmpeg')
  if ffmpeg:subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(raw),'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True);raw.unlink()
  else:raw.replace(dest)
  cap=cv2.VideoCapture(str(dest));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==end-start+1;cap.release();case['video']=str(dest.relative_to(OUT));case['video_frames']=[start,end];print('VIDEO',case['case_id'],flush=True)
 (OUT/'examples.json').write_text(json.dumps(cases,indent=2))
if __name__=='__main__':main()
