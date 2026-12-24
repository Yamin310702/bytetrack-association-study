"""Small explicit insertions into our own pinned tracker; original source stays read-only."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 src=(HERE.parent/'selective_gap_gate_v48/tracker.py').read_text()
 def change(a,b):
  nonlocal src
  assert src.count(a)==1,a;src=src.replace(a,b)
 change('from features import make,assign','from features import make,assign\nfrom weak_rules import weak_mask')
 change('max_low_gap=1,gate_mode="baseline"):', 'max_low_gap=1,gate_mode="baseline",weak_mode="off"):\n        if weak_mode not in ["off","raw","safe","safe_chain"]:raise ValueError("Invalid weak_mode")\n        self.weak_mode=weak_mode;self.weak_audits=[];self.weak_continuations=set()')
 change('        used_tracks=set();used_dets=set();outputs=[]','        weak=np.flatnonzero((d[:,4]>=.08)&(d[:,4]<cfg.low)).tolist()\n        used_tracks=set();used_dets=set();outputs=[]')
 change("            elapsed=self.frame-t.last_seen;t.filter.update(d[k,:4]);t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])))", "            if stage=='weak_recovery':self.weak_continuations.add(t.id)\n            else:self.weak_continuations.discard(t.id)\n            elapsed=self.frame-t.last_seen;t.filter.update(d[k,:4]);t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])))")
 change('                pairs=assign(reward,allowed)', '''                details=[]
                if stage_name=='weak_recovery':allowed,details=weak_mask(reward,allowed,modelmask,pf,self.weak_mode)
                pairs=assign(reward,allowed)
                if stage_name=='weak_recovery':
                    chosen=set(pairs)
                    for r in details:
                        i,j=r['row'],r['column'];t=pool[i];k=indices[j];when=self.gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when)
                        self.weak_audits.append(dict(frame=self.frame,track_id=t.id,source_frame=t.last_seen,source_box=t.box.tolist(),source_history=[[h[0],h[1].tolist()] for h in t.history[-2:]],gallery_frame=when,gallery_box=gh[1].tolist(),gap=self.frame-t.last_seen-1,det_index=k,det_box=d[k,:4].tolist(),det_score=float(d[k,4]),IoU=float(overlap[i,j]),assigned=(i,j) in chosen,**r))''')
 anchor="        self.tracks=[t for t in self.tracks if t.confirmed]\n"
 change(anchor,"        if self.weak_mode!='off':stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and (self.frame-t.last_seen-1==1 or (self.weak_mode=='safe_chain' and self.frame-t.last_seen-1==0 and t.id in self.weak_continuations))],weak,cfg.low_iou,'weak_recovery')\n"+anchor)
 (HERE/'recovery_tracker.py').write_text(src)
if __name__=='__main__':main()
