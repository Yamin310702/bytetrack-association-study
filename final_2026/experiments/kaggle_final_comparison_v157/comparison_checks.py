"""Synthetic tests for pinned official tracing and transparent position metrics."""
from common_bounded import *
from official_adapter import *
from motion_diagnostic import OfficialDiagnostic,CombinedDiagnostic
from position_metrics import error_fields,stats,select_prior
from types import SimpleNamespace
import combined_checks

def sequence():
    result=[]
    for f in range(1,18):
        d=[[20+f,30,60+f,130,.9]]
        if f not in [6,7,8]:d.append([180-f,40,220-f,140,.9])
        result.append(np.asarray(d,np.float32))
    return result

def official_run(log):
    tracker=new_official(30);diag=OfficialDiagnostic(tracker,'Official_ByteTrack','toy',30) if log else None;out=[]
    try:
        for f,d in enumerate(sequence(),1):
            if diag:diag.before(f)
            out.extend(official_export(f,official_step(tracker,d,dict(h=240,w=320))))
    finally:
        if diag:diag.close()
    return np.asarray(out,float),diag

def combined_run(log):
    own=SimpleNamespace(tracker=base.Tracker(30,'Geometry'),decoder=SimpleNamespace(aliases={0:{}}),seed=0)
    diag=CombinedDiagnostic(own,'Combined_s0','toy',30) if log else None;out=[]
    try:
        for f,d in enumerate(sequence(),1):
            vectors=np.zeros((len(d),512),np.float32);vectors[:,0]=1
            out.extend(own.tracker.update(d,vectors))
            if diag:diag.after(f)
    finally:
        if diag:diag.close()
    return np.asarray(out,float),diag

def main():
    combined_checks.main()
    a,_=official_run(False);b,diag=official_run(True);assert np.array_equal(a,b) and diag.rows and all(r['source_frame']<r['frame'] for r in diag.rows)
    a,_=combined_run(False);b,diag=combined_run(True);assert np.array_equal(a,b) and diag.checked>0 and diag.rows
    x=error_fields([1,0,3,2],[0,0,2,2],640,480);assert x['l2_px']==1 and x['l2_diag_pct']==.125 and x['dx_px']==1 and x['dy_px']==0
    y=dict(x,l2_px=3,l2_diag_pct=.375,dx_px=3);s=stats([x,y]);assert s['mean_l2_px']==2 and s['rmse_l2_px']==np.sqrt(5) and stats([])['mean_l2_px'] is None
    rs=[dict(scene='x',frame=10,gt_id=1,gap_frames=3,raw_id=1,l2_px=0),dict(scene='x',frame=10,gt_id=1,gap_frames=1,raw_id=2,l2_px=99)]
    assert select_prior(rs)['x',10,1]['raw_id']==2,'Selection must use prior metadata,not target error.'
    print('COMPARISON CHECKS PASSED: official/Combined diagnostic tracing preserves outputs,actual/shadow prior checks,known centre errors/RMSE/normalization,empty metrics and non-oracle duplicate selection.',flush=True)

if __name__=='__main__':main()
