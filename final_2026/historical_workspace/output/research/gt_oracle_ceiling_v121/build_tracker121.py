"""Generate an isolated instrumented tracker; never edit the frozen parent."""
from pathlib import Path
H=Path(__file__).resolve().parent
p=H.parent/'appearance_memory_v84/tracker84.py'
s=p.read_text()
s=s.replace('            allowed=overlap>=minimum','''            allowed=overlap>=minimum
            if getattr(self,'oracle_mode',None)=='gate':
                row={q.id:i for i,q in enumerate(pool)};col={k:j for j,k in enumerate(indices)}
                for tid,k,g in getattr(self,'oracle_pairs',[]):
                    if tid in row and k in col:
                        i,j=row[tid],col[k]
                        self.oracle_log.append(dict(frame=self.frame,GT=g,source=tid,det=k,stage=stage_name,action='existing_edge' if allowed[i,j] else 'expanded_gate',IoU=float(overlap[i,j])))
                        allowed[i,j]=True''')
anchor="        stage([t for t in self.tracks if t.confirmed],high,cfg.high_iou,'high')"
assert s.count(anchor)==1
s=s.replace(anchor,'''        if getattr(self,'oracle_mode',None)=='force':
            live={q.id:q for q in self.tracks if q.confirmed}
            for tid,k,g in getattr(self,'oracle_pairs',[]):
                if tid not in live:
                    self.oracle_log.append(dict(frame=self.frame,GT=g,source=tid,det=k,action='expired_or_unconfirmed'));continue
                if tid in used_tracks or k in used_dets:
                    self.oracle_log.append(dict(frame=self.frame,GT=g,source=tid,det=k,action='reservation_conflict'));continue
                q=live[tid]
                stage_name='high' if d[k,4]>=cfg.high else ('low' if q.last_seen==self.frame-1 else 'recovery')
                ov=float(iou_matrix([predictions[tid]],d[[k],:4])[0,0])
                self.oracle_log.append(dict(frame=self.frame,GT=g,source=tid,det=k,stage=stage_name,action='forced_live_pair',IoU=ov,gap=self.frame-q.last_seen-1))
                update_track(q,k,stage_name,ov)
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks],[k for k in high if k not in used_dets],cfg.high_iou,'high')''')
s=s.replace("t.last_seen==self.frame-1],low,cfg.low_iou,'low')","t.last_seen==self.frame-1],[k for k in low if k not in used_dets],cfg.low_iou,'low')")
assert s!=p.read_text()
(H/'oracle_tracker121.py').write_text('"""GT-assisted OFFLINE DIAGNOSTIC ONLY. Generated from frozen tracker84."""\n'+s)
print('Generated isolated tracker:',H/'oracle_tracker121.py')
