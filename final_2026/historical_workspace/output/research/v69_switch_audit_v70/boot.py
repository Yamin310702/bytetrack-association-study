from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'rivalry_training_v69'))
import common as c
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
OLD='V66_frozen';NEW='rival_ambiguous'

