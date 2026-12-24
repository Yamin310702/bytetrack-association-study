"""Boundary/priority tests; tests never use GT to drive runtime matching."""
import sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from gap_tracker import Tracker,Config

def main():
 high=np.array([[0.,0.,20.,60.,.9]]);low=high.copy();low[:,4]=.2;count=0
 for k in range(4):
  for missing in range(5):
   t=Tracker(Config(low_recovery_gap=k));assert t.update(high)[0][1]==1
   for _ in range(missing):t.update([])
   result=t.update(low);assert bool(result)==(missing<=k)
   if result:assert result[0][1]==1 and t.events[-1]['stage']==('low' if missing==0 else 'recovery')
   count+=1
  t=Tracker(Config(low_recovery_gap=k));t.update(high)
  for _ in range(5):t.update([])
  assert t.update(high)[0][1]==1 # High-score recovery buffer not restricted by low-gap k.
  t=Tracker(Config(low_recovery_gap=k));assert t.update(low)==[] and t.tracks==[]
 # Lost B has IoU1.0; active A has IoU.6. Active priority must prevent lost B stealing the box.
 t=Tracker(Config(low_recovery_gap=3));t.update([[0,0,20,60,.9],[5,0,25,60,.9]]);assert t.update(high)[0][1]==1
 result=t.update([[5,0,25,60,.2]]);assert len(result)==1 and result[0][1]==1 and t.events[-1]['stage']=='low'
 # Expired tracks are not resurrected even when the configured gap allows them.
 t=Tracker(Config(max_missed=1,low_recovery_gap=3));t.update(high);t.update([]);t.update([]);assert t.update(low)==[]
 out=HERE/'results';out.mkdir(exist_ok=True);checks=dict(gap_boundary_cases=count,active_priority_verified=True,no_low_births_all_gaps=True,high_stage_buffer_unchanged=True,lifecycle_expiry_respected=True)
 (out/'unit_checks.json').write_text(json.dumps(checks,indent=2));print('PASS',checks)
if __name__=='__main__':main()
