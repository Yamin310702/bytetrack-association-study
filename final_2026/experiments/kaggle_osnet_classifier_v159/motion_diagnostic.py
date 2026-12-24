"""GT-free prior logging in diagnostic reference ONLY, never performance runs."""
from common_bounded import *
import copy
from matching_geometry import hold_observed_size

def row(method,scene,frame,raw_id,source_id,last_seen,confirmed,mode,box,fps):
    box=np.asarray(box,float);assert box.shape==(4,) and np.isfinite(box).all()
    return dict(method=method,scene=scene,frame=frame,raw_id=int(raw_id),source_output_id=source_id,source_frame=int(last_seen),gap_frames=int(frame-last_seen),gap_seconds=(frame-last_seen)/fps,confirmed=bool(confirmed),mode=mode,l=float(box[0]),t=float(box[1]),r=float(box[2]),b=float(box[3]))

class OfficialDiagnostic:
    def __init__(self,tracker,method,scene,fps):
        self.tracker=tracker;self.method=method;self.scene=scene;self.fps=fps;self.frame=0;self.rows=[]
        self.cls=base.OFFICIAL['byte_tracker'].STrack;self.original=self.cls.multi_predict
        def traced(tracks):
            self.original(tracks)  # actual original prediction, exactly once
            for t in tracks:self.rows.append(row(method,scene,self.frame,t.track_id,int(t.track_id),t.frame_id,t.is_activated,'official_kalman',t.tlbr,fps))
        self.cls.multi_predict=staticmethod(traced)
    def before(self,frame):self.frame=frame
    def close(self):self.cls.multi_predict=staticmethod(self.original)

class CombinedDiagnostic:
    def __init__(self,own,method,scene,fps):
        self.own=own;self.method=method;self.scene=scene;self.fps=fps;self.rows=[];self.source={};self.shadow={};self.checked=0
        self.original_update=own.tracker.update;self.original_policy=getattr(own.tracker,'memory_policy',None)
        def update(d,v,centres=None):
            centres={} if centres is None else centres;t=own.tracker;f=t.frame+1;cfg=t.config;self.shadow={}
            survivors=[q for q in t.tracks if f-q.last_seen-1<=(cfg.max_missed if q.confirmed else 0)]
            for q in survivors:
                # Read-only reconstructed prior; copied KF state, not a second
                # predict on the real filter. Verified at actual stage callbacks.
                pred=copy.deepcopy(q.filter).predict()
                if q.confirmed and q.state=='lost':pred=hold_observed_size(pred,q.box)
                if q.id in centres:
                    delta=np.asarray(centres[q.id])-(pred[:2]+pred[2:])/2;pred=pred+np.tile(delta,2)
                self.shadow[q.id]=pred.copy();entry=self.source.get(q.id)
                source_id=entry[1] if entry is not None and entry[0]==q.last_seen else None
                mode='kalman_plus_current_visual_motion' if q.id in centres else 'own_kalman'
                self.rows.append(row(method,scene,f,q.id,source_id,q.last_seen,q.confirmed,mode,pred,fps))
            return self.original_update(d,v,centres)
        def policy(t,stage,pool,indices,ov,pred,d,v,reward,allowed):
            for q in pool:
                assert np.array_equal(pred[q.id],self.shadow[q.id]),'Shadow prior differs from actual matching prediction.'
                self.checked+=1
            if self.original_policy is not None:return self.original_policy(t,stage,pool,indices,ov,pred,d,v,reward,allowed)
            return reward,allowed
        own.tracker.update=update;own.tracker.memory_policy=policy
    def after(self,frame):
        aliases=self.own.decoder.aliases[self.own.seed]
        for q in self.own.tracker.tracks:
            if q.last_seen==frame:self.source[q.id]=(frame,int(aliases.get(q.id,q.id)))
    def close(self):
        self.own.tracker.update=self.original_update
        self.own.tracker.memory_policy=self.original_policy
