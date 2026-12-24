"""Isolated recovery adapter; original modular tracker remains unchanged."""
from pathlib import Path
import difflib,hashlib,json
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'modular_tracker.py'
def main():
    original=SOURCE.read_text();source=original.replace('    max_missed: int = 30\n','    max_missed: int = 30\n    low_recovery_gap: int = 0\n')
    marker='        self.config,self.frame,self.next_id = config,0,1\n'
    source=source.replace(marker,"        if type(config.low_recovery_gap) is not int or config.low_recovery_gap<0:\n            raise ValueError('low_recovery_gap must be a nonnegative integer')\n"+marker)
    marker='        # 3. Confirm tentative tracks using remaining high-score detections.\n'
    assert source.count(marker)==1
    source=source.replace(marker,"        # Extra recovery: active tracks keep first use of low boxes.\n        if cfg.two_stage and cfg.low_recovery_gap:\n            lost = [t for t in self.tracks if t.confirmed and t.id not in used_tracks\n                    and 1 <= self.frame-t.last_seen-1 <= cfg.low_recovery_gap]\n            stage(lost,[k for k in low if k not in used_dets],cfg.low_iou,'recovery')\n"+marker)
    source=source.replace("                t,k=pool[i],indices[j]\n","                t,k=pool[i],indices[j]\n                missed_frames=self.frame-t.last_seen-1\n").replace("stage=name,IoU=float(ov[i,j])","stage=name,IoU=float(ov[i,j]),missed_frames=missed_frames")
    (HERE/'gap_tracker.py').write_text(source);(HERE/'adapter.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),source.splitlines(True),fromfile='original_modular_tracker.py',tofile='gap_tracker.py')))
    (HERE/'adapter_provenance.json').write_text(json.dumps(dict(original_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),adapter_sha256=hashlib.sha256((HERE/'gap_tracker.py').read_bytes()).hexdigest(),change='Additional leftover-low recovery for confirmed lost tracks with1..k missed frames; active low association has priority. Only k changes across variants.'),indent=2))
if __name__=='__main__':main()
