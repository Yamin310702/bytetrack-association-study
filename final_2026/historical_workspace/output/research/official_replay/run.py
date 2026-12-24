"""Fresh pinned ByteTrack replay with explicit local compatibility changes."""
import csv,hashlib,importlib.util,inspect,json,sys,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ARCH=ROOT/'official_controlled_comparison_review';OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE/'deps'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['yolox','yolox.tracker']:
 p=types.ModuleType(name);p.__path__=[str(HERE/'vendor')];sys.modules[name]=p
loaded={};changes={}
for name in ['kalman_filter','basetrack','matching','byte_tracker']:
 path=HERE/'vendor'/(name+'.py');source=path.read_text();patched=source.replace('dtype=np.float)','dtype=float)').replace('dtype=np.float,','dtype=float,')
 changes[name]=dict(sha256=sha(path),numpy_alias_replaced=source!=patched)
 module=types.ModuleType('yolox.tracker.'+name);module.__file__=str(path);module.__package__='yolox.tracker';sys.modules[module.__name__]=module
 setattr(sys.modules['yolox.tracker'],name,module);exec(compile(patched,str(path),'exec'),module.__dict__);loaded[name]=module
mod=loaded['byte_tracker'];matching=loaded['matching'];base=loaded['basetrack']
expected=(HERE/'vendor/byte_tracker.py').read_text().replace('dtype=np.float)','dtype=float)').replace('inds_second = np.logical_and(inds_low, inds_high)','inds_second = np.zeros_like(scores, dtype=bool)')
assert expected==(ARCH/'high_only_source.py').read_text(),'Pinned source does not reconstruct archive ablation'
split=json.loads((ARCH/'split_info.json').read_text());env=json.loads((ARCH/'environment.json').read_text());cache_info=json.loads((ARCH/'cache_info.json').read_text())

def replay(scene,info,raw,offsets,frame_rate):
 base.BaseTrack._count=0
 args=SimpleNamespace(**env['shared_settings'][scene]);tracker=mod.BYTETracker(args,frame_rate=frame_rate)
 plain=matching.linear_assignment;events=[];state=[];owner=[0]
 def traced(cost_matrix,thresh):
  result=plain(cost_matrix,thresh)
  caller=inspect.currentframe().f_back
  local=caller.f_locals
  if 'detections_second' in local and local.get('dists') is cost_matrix:stage='unconfirmed' if 'unconfirmed' in local and thresh==.7 else 'low'
  else:stage='high'
  tracks=local.get('unconfirmed',[]) if stage=='unconfirmed' else local.get('r_tracked_stracks',[]) if stage=='low' else local.get('strack_pool',[])
  dets=local.get('detections_second',[]) if stage=='low' else local.get('detections',[])
  for a,b in result[0]:
   events.append(dict(sequence=scene,frame=owner[0],stage=stage,track_id=tracks[int(a)].track_id,
      detection_index=int(b),score=float(dets[int(b)].score),cost=float(cost_matrix[a,b]),limit=float(thresh)))
  return result
 matching.linear_assignment=traced
 rows=[]
 try:
  for f,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
   owner[0]=f
   # Float32 five-column input preserves archived obj*class and scale arithmetic.
   segment=raw[a:b].copy();inp=np.c_[segment[:,:4],segment[:,4]*segment[:,5]]
   tracks=tracker.update(inp,[info['height'],info['width']],[800,1440])
   for t in tracks:
    x,y,w,h=t.tlwh
    rows.append((f,t.track_id,float(x),float(y),float(w),float(h),float(t.score)))
   state.append(dict(sequence=scene,frame=f,tracked=len(tracker.tracked_stracks),lost=len(tracker.lost_stracks),removed=len(tracker.removed_stracks),export_candidates=len(tracks)))
 finally:matching.linear_assignment=plain
 return rows,events,state,tracker.max_time_lost

def format_rows(rows,area,ratio):
 return ''.join(f'{f},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{s:.2f},-1,-1,-1\r\n' for f,tid,x,y,w,h,s in rows if w*h>area and (ratio is None or w/h<=ratio))
def writecsv(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 summary=[];all_events=[];all_states=[]
 plan=dict(revision=env['byte_revision'],sources=changes,input='Archived float32 post-NMS boxes, obj*class score, five-column NumPy branch. No detector rerun.',
  wrapper_candidates='Explicit archive-wrapper probes: constructor frame_rate 30 or source FPS; minimum area 0/10/100 and max aspect ratio None/1.6. These compare archive reproduction, not GT accuracy.',
  compatibility='Only deprecated NumPy float aliases replaced. Genuine LAP 0.5.13 and cython_bbox 0.1.5. PyTorch imports unchanged.',run_sha256=sha(Path(__file__)))
 (OUT/'plan.json').write_text(json.dumps(plan,indent=2))
 for scene,info in split.items():
  cache=ARCH/'cache'/(scene+'.npz');assert sha(cache)==cache_info[scene]['cache_sha256']
  with np.load(cache) as d:raw=d['boxes'].copy();offsets=d['offsets'].copy()
  expected=(ARCH/'trackers/full_bytetrack/data'/(scene+'.txt')).read_bytes()
  candidates=[];saved=None
  for rate in dict.fromkeys([30,info['fps']]):
   rows,events,states,buffer=replay(scene,info,raw,offsets,rate)
   for area in [0,10,100]:
    for ratio in [None,1.6]:
     output=format_rows(rows,area,ratio).encode();exact=output==expected
     candidates.append(dict(frame_rate=rate,minimum_area=area,max_aspect_ratio=ratio,buffer=buffer,rows=output.count(b'\n'),archive_exact=exact))
     if exact and saved is None:saved=(output,events,states)
  row=dict(sequence=scene,frames=info['validation_frames'],any_exact_wrapper=any(r['archive_exact'] for r in candidates),candidates=candidates)
  summary.append(row)
  if saved:
   dest=OUT/'predictions'/ (scene+'.txt');dest.parent.mkdir(exist_ok=True);dest.write_bytes(saved[0]);all_events.extend(saved[1]);all_states.extend(saved[2])
  print(scene,'archive exact:',row['any_exact_wrapper'],flush=True)
  (OUT/'replay_checks.json').write_text(json.dumps(summary,indent=2))
  writecsv(OUT/'association_events.csv',all_events);writecsv(OUT/'frame_states.csv',all_states)
 checks=dict(all_seven_archives_exact=len(summary)==7 and all(r['any_exact_wrapper'] for r in summary),fresh_official_replay=True,frames=sum(r['frames'] for r in summary),pinned_source_matches_archived_ablation=True,association_event_rows=len(all_events))
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2));print(checks,flush=True)
if __name__=='__main__':main()
