from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;V74=ROOT/'safe_recovery_enrichment_v74'
sys.path.insert(0,str(V74))
import common as c
OUT=HERE/'results';SEED=20261202
def read(path):
 import csv
 with path.open() as f:return list(csv.DictReader(f))
def archive(arm,seq):return V74/'results/tracking/validation_development_half/MOT17/trackers'/f'{arm}_s{SEED}'/'data'/f'{seq}.txt'
