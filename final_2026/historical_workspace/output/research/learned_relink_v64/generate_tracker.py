from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 src=(HERE.parent/'selective_gap_gate_v48/tracker.py').read_text()
 def change(a,b):
  nonlocal src
  assert src.count(a)==1,a;src=src.replace(a,b)
 change('from gate import expand_gate','from gate import expand_gate\nfrom eligibility import candidate_mask')
 change('max_low_gap=1,gate_mode="baseline"):', 'max_low_gap=1,gate_mode="baseline",relink_enabled=False,relink_scorer=None):')
 change('        self.gate_mode=gate_mode;self.gate_stats=[]','        self.relink_enabled=relink_enabled;self.relink_scorer=relink_scorer;self.relink_stats=[]\n        self.gate_mode=gate_mode;self.gate_stats=[]')
 change('            allowed=overlap>=minimum','            allowed=overlap>=minimum\n            if stage_name=="relink":\n                allowed=candidate_mask(pool,indices,d,vectors,self.gallery,outputs)\n                self.relink_stats.append(dict(frame=self.frame,rows=len(pool),candidates=len(indices),eligible_edges=int(allowed.sum())))')
 change('                    dp,dq=self.scorer(pf,qf);reward[modelmask]+= (dp-dq[:,None])[modelmask]','                    predict=self.relink_scorer if stage_name=="relink" and self.relink_scorer is not None else self.scorer\n                    dp,dq=predict(pf,qf);reward[modelmask]+= (dp-dq[:,None])[modelmask]')
 anchor='        self.tracks=[t for t in self.tracks if t.confirmed]'
 change(anchor,'        if self.relink_enabled:\n            stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and 1<=self.frame-t.last_seen-1<=15 and len(t.history)>=2 and t.id in self.gallery],\n                [k for k in high+low if k not in used_dets],cfg.low_iou,"relink")\n'+anchor)
 (HERE/'relink_tracker.py').write_text(src)
if __name__=='__main__':main()
