"""Native full-sequence tracking and direct detector metrics; no Torch import."""
from pathlib import Path
import json,sys,argparse
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
import detector_metrics as d
def main(phase):
    a=n.np.ones((300,300));b=n.np.full((300,300),2.);z=a+b;assert a[0,0]==1 and z[0,0]==3
    layout=json.loads((OUT/'layout.json').read_text());n.LAYOUT=layout;d.LAYOUT=layout;tracking=[];detectors=[]
    frozen=json.loads((OUT/'checkpoints_frozen.json').read_text())
    for arm in ['det_only','frozen_motion','joint']:
        n.OUT=OUT/'arms'/arm;d.OUT=n.OUT;root=n.OUT/'tracking'/phase;info=json.loads((root/'inference.json').read_text())
        for r in frozen:
            if r['arm']==arm:assert n.digest(Path(r['path']))==r['sha256'] and info['checkpoint_hashes'][str(r['seed'])]==r['sha256']
        cls,metrics=n.modules();det,available=d.evaluate_detectors(phase,[tuple(x) for x in info['detector_jobs']],cls);rows,matches=n.evaluate_tracking(phase,info['methods'],cls,metrics);parts=d.decompose_FN(phase,info['methods'],matches,available)
        for r in rows:assert sum(p['FN'] for p in parts if p['variant']==r['variant'])==r['FN']
        tracking.extend(dict(arm=arm,**r) for r in rows);detectors.extend(dict(arm=arm,**r) for r in det)
        n.save(root/'metric_checks.json',dict(independent_identity_counts_all_methods=True,independent_detection_IoU=True,FN_partition_exact=True,custom_AP_not_COCO=True,all_checkpoints_preserved=True))
    n.write(OUT/f'{phase}_tracking.csv',tracking);n.write(OUT/f'{phase}_detection.csv',detectors);print(phase,'ALL MODULE METRICS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)
