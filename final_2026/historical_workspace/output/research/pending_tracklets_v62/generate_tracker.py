from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 s=(HERE.parent/'selective_gap_gate_v48/tracker.py').read_text()
 def change(a,b):
  nonlocal s
  assert s.count(a)==1,a;s=s.replace(a,b)
 change('from features import make,assign','from features import make,assign\nfrom pending import Pending')
 change('max_low_gap=1,gate_mode="baseline"):', 'max_low_gap=1,gate_mode="baseline",pending_mode="off"):\n        self.pending=Pending(pending_mode)')
 a='        self.tracks=[t for t in self.tracks if t.confirmed]\n';change(a,'        self.pending.step(self,d,vectors,predictions,used_tracks,used_dets,outputs)\n'+a)
 change('        assert len({q[1] for q in outputs})==len(outputs)','        self.pending.start(self,d,vectors,predictions,used_dets,Track)\n        assert len({q[1] for q in outputs})==len(outputs)')
 (HERE/'pending_tracker.py').write_text(s)
if __name__=='__main__':main()
