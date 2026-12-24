from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'rejection_preservation_v71'))
import common as c
OUT=HERE/'results';OUT.mkdir(exist_ok=True);METHOD='preserve_rejection'
sys.path.insert(0,str(ROOT/'epoch4_fn_audit_v61'))
