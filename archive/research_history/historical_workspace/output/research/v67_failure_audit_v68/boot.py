from pathlib import Path
import sys, importlib.util
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'frozen_sequence_holdout_v67'))
import common as c
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)

