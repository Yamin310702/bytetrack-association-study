from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 s=(HERE.parent/'selective_gap_gate_v48/tracker.py').read_text();assert s.count('from gate import expand_gate')==1;(HERE/'tracker.py').write_text(s.replace('from gate import expand_gate','from selective_gate import expand_gate'))
if __name__=='__main__':main()
