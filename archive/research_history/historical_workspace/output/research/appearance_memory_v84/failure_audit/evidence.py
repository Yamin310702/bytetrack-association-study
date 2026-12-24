from pathlib import Path
import csv,json,collections,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
H=Path(__file__).resolve().parent;R=H.parent/'results';ROOT=H.parents[2];read=lambda f:list(csv.DictReader(f.open()));cases=read(H/'cases35.csv');frames=read(H/'return_frames.csv');edges=read(H/'correct_candidate_edges.csv');p=json.loads((R/'plan.json').read_text());parent=json.loads((ROOT/'research/safe_recovery_enrichment_v74/results/plan.json').read_text());matches=read(R/'tracking/validation/CLEAR_matches.csv');eps=read(R/'occlusion_episodes.csv');eps={r['episode']:r for r in eps if r['method']=='V82'};handoffs=[]
for c in cases:
 if c['primary_category']!='old_ID_handoff':continue
 e=eps[c['episode']];rr=[r for r in matches if r['variant']=='V82' and r['sequence']==c['scene'] and int(r['track_id'])==int(c['old_ID']) and int(r['gt_id'])!=int(c['GT']) and int(e['low_start'])<=int(r['frame'])+p['boundaries'][c['scene']]<=int(e['return_frame'])+4];assert rr;first=min(rr,key=lambda r:int(r['frame']));handoffs.append(dict(episode=c['episode'],scene=c['scene'],intended_GT=c['GT'],old_track_ID=c['old_ID'],first_handoff_frame=int(first['frame'])+p['boundaries'][c['scene']],wrong_GT=first['gt_id'],handoff_matched_frames=len(rr)))
with (H/'handoff_pairs.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(handoffs[0]));w.writeheader();w.writerows(handoffs)
# Fixed illustrative cases representing a close gate, ineligible gap, expired identity (not selected by improvement).
keys=['MOT17-05-FRCNN:42:450:460','MOT17-04-FRCNN:80:531:547','MOT17-04-FRCNN:3:804:991'];fig,axes=plt.subplots(1,3,figsize=(10,4.8));metadata=[]
for ax,key in zip(axes,keys):
 c=next(c for c in cases if c['episode']==key);inp=next(i for i in parent['full_inputs'] if i['sequence']==c['scene']);gate=next((e for e in edges if e['episode']==key and e['unique_owner']==c['GT']),None);ff=next(f for f in frames if f['episode']==key and int(f['unique_correct_detections']));f=int(gate['frame']) if gate else int(ff['frame']);z=np.load(next(i['path'] for i in p['inputs'] if i['scene']==c['scene']));lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];idx=int(gate['det_index']) if gate else int(ff['unique_det_indices'].split(';')[0]);box=d[idx,:4];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);g=gt[(gt[:,0]==f)&(gt[:,1]==int(c['GT']))][0];gb=g[2:6].copy();gb[2:]+=gb[:2];im=plt.imread(Path(inp['images'])/f'{f:06d}.jpg');ax.imshow(im);draw=[(gb,'#182e3b','GT'),(box,'#d68e35','Detection')]
 if gate:draw.append((np.array([float(x) for x in gate['pred_box'].split(';')]),'#137e7b','Motion prediction'))
 for b,color,label in draw:ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,color=color,linewidth=2,label=label))
 allb=np.array([b for b,_,_ in draw]);xmin,ymin=allb[:,:2].min(0);xmax,ymax=allb[:,2:].max(0);pad=(ymax-ymin)*.2;ax.set_xlim(max(0,xmin-pad),min(im.shape[1],xmax+pad));ax.set_ylim(min(im.shape[0],ymax+pad),max(0,ymin-pad));ax.set_xticks([]);ax.set_yticks([])
 msg=f"IoU {float(gate['prediction_IoU']):.3f} < low gate 0.50" if gate else f"Missing gap {ff['missing_gap_before']} > allowed 4" if c['primary_category']=='stage_or_gap_ineligible' else f"Old ID {c['old_ID']} already deleted"
 ax.set_title(f"Scene {c['scene'][6:8]} / GT {c['GT']} / frame {f}\n{msg}",fontsize=10);ax.legend(loc='lower center',fontsize=7,framealpha=.9);metadata.append(dict(episode=key,frame=f,reason=msg))
fig.suptitle('Correct detections exist, but memory scoring cannot create a missing matching opportunity',fontsize=12);fig.tight_layout();fig.savefig(H/'three_blockers.png',dpi=180,bbox_inches='tight');plt.close(fig);(H/'example_metadata.json').write_text(json.dumps(metadata,indent=2));print(handoffs)
