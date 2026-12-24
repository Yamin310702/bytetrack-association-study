from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;V78=ROOT/'gate_score_diagnostics_v78';OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'safe_recovery_enrichment_v74'))
import common as c
parent=c.module('v79_frozen_v78',V78/'boot.py')
sys.path.insert(0,str(HERE))
save=c.save;write=c.write;sha=c.sha;module=c.module;read=parent.read
def verify():return parent.verify()
def records():return [r for f in sorted((V78/'results/runs').glob('*.json')) for r in json.loads(f.read_text())['records']]
