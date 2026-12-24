"""Only locked completed predictions are sent to native whole-sequence TrackEval."""
from common_bounded import *
import argparse,configparser
import native_metrics_portable as n

def main(out):
    out=Path(out).resolve();done=json.loads((out/'COMPLETE.json').read_text());assert done['predictions_locked_before_GT']
    p=json.loads((out/'STARTED.json').read_text());assert base.digest(out/'STARTED.json')==json.loads((out/'plan_lock.json').read_text())['sha256']
    for r in done['files']:assert base.digest(out/r['path'])==r['sha256']
    layout=json.loads((out/'layout.json').read_text());gtroot=out/'evaluation_GT'
    for scene,info in layout['full'].items():
        f=gtroot/scene/'gt/gt.txt';f.parent.mkdir(parents=True,exist_ok=True)
        lines=[line for line in (ASSETS/'data'/scene/'gt/gt.txt').read_text().splitlines() if line.strip() and int(float(line.split(',')[0]))<=info['validation_frames']]
        f.write_text('\n'.join(lines)+'\n');cfg=configparser.ConfigParser();cfg.read(ASSETS/'data'/scene/'seqinfo.ini');cfg['Sequence']['seqLength']=str(info['validation_frames'])
        with (f.parent.parent/'seqinfo.ini').open('w') as h:cfg.write(h)
    n.OUT=out;n.LAYOUT={'splits':layout};cls,metrics=n.modules()
    def dataset(cls,root,split,methods):
        cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gtroot),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
    n.dataset=dataset;n.evaluate_tracking('full',p['methods'],cls,metrics)
    base.save(out/'EVALUATION_COMPLETE.json',dict(native_whole_sequence_combination=True,independent_global_IDTP_check=True,GT_runtime=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args().out)
