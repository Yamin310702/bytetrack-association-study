"""Offline inverse identity transitions, not official IDSW or true occlusion labels."""
import csv,collections
from pathlib import Path

def measure(root,boundaries):
 matches=list(csv.DictReader((root/'CLEAR_matches.csv').open()));hist=collections.defaultdict(list)
 for r in matches:hist[r['variant'],r['sequence'],r['track_id']].append(r)
 out=[]
 for (method,scene,tid),rr in hist.items():
  rr.sort(key=lambda r:int(r['frame']));previous=None
  for r in rr:
   if previous is not None and previous['gt_id']!=r['gt_id']:out.append(dict(method=method,scene=scene,track_id=tid,frame=int(r['frame'])+boundaries.get(scene,0),from_GT=previous['gt_id'],to_GT=r['gt_id'],previous_match_frame=int(previous['frame'])+boundaries.get(scene,0)))
   previous=r
 return out
