"""Additional active-track priority and tentative-lifecycle controls."""
import json
from pathlib import Path
import numpy as np
from tracker import Detection,Tracker,VARIANTS,controls

assert controls()
a=np.array([100.,100.,200.,200.]);b=np.array([120.,100.,220.,200.])
checks={}
for name in VARIANTS:
    t=Tracker(name)
    assert not t.update([Detection(a.copy(),.9),Detection(b.copy(),.9)])
    assert len(t.update([Detection(a.copy(),.9),Detection(b.copy(),.9)]))==2
    assert t.update([Detection(b.copy(),.9)])[0].track_id==2
    out=t.update([Detection((a+b)*.5,.2)])
    assert len(out)==1 and out[0].track_id==2 and out[0].stage=='low'
    assert not t.recovery_events
    checks[name+'_active_track_priority']=True
    t=Tracker(name)
    assert not t.update([Detection(a.copy(),.9)])
    assert not t.update([])
    assert not t.update([Detection(a.copy(),.9)])
    assert t.tracks[0].id==2
    checks[name+'_tentative_confirmation_requires_next_frame']=True
root=Path(__file__).resolve().parent/'results';root.mkdir(exist_ok=True)
(root/'additional_controls.json').write_text(json.dumps(checks,indent=2)+'\n')
print('PASS: active tracks get detection priority; tentative tracks expire after a missed confirmation.')
