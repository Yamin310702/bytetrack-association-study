from pathlib import Path
H=Path(__file__).resolve().parent
s=(H.parent/'appearance_memory_v84/tracker84.py').read_text()
s='from joint122 import JointMixin\n'+s.replace('class Tracker:','class Tracker(JointMixin):')
anchor="""        stage([t for t in self.tracks if t.confirmed],high,cfg.high_iou,'high')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and t.last_seen==self.frame-1],low,cfg.low_iou,'low')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and 1<=self.frame-t.last_seen-1<=cfg.low_recovery_gap],
            [k for k in low if k not in used_dets],cfg.low_iou,'recovery')"""
assert s.count(anchor)==1
replacement="""        if getattr(self,'joint_margin',None) is None:
"""+'\n'.join('    '+line for line in anchor.splitlines())+"""
        else:
            planned=self.joint_assign(predictions,d,vectors,high,low)
            byid={q.id:q for q in self.tracks}
            for tid,k,name,ov in planned:update_track(byid[tid],k,name,ov)"""
s=s.replace(anchor,replacement)
(H/'tracker122.py').write_text('"""Isolated tracker copy: original confirmation, lifecycle and EMA retained."""\n'+s)
print(H/'tracker122.py')
