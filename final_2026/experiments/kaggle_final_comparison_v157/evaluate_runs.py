"""Native accuracy, then reference-only position diagnostics, after forward lock."""
from common_bounded import *
import argparse,configparser
import native_metrics_portable as n
from position_metrics import evaluate_positions

def main(path):
    out=Path(path).resolve();p=json.loads((out/'STARTED.json').read_text());d=json.loads((out/'COMPLETE.json').read_text());assert d['predictions_locked_before_GT'];assert_plan(out,p)
    for r in d['files']:assert base.digest(out/r['path'])==r['sha256']
    layout=json.loads((out/'layout.json').read_text());gtroot=out/'evaluation_GT'
    for scene,info in layout['full'].items():
        f=gtroot/scene/'gt/gt.txt';f.parent.mkdir(parents=True,exist_ok=True)
        lines=[x for x in (ASSETS/'data'/scene/'gt/gt.txt').read_text().splitlines() if x.strip() and int(float(x.split(',')[0]))<=info['validation_frames']]
        f.write_text('\n'.join(lines)+'\n');cfg=configparser.ConfigParser();cfg.read(ASSETS/'data'/scene/'seqinfo.ini');cfg['Sequence']['seqLength']=str(info['validation_frames'])
        with (f.parent.parent/'seqinfo.ini').open('w') as h:cfg.write(h)
    n.OUT=out;n.LAYOUT={'splits':layout};cls,metrics=n.modules()
    def dataset(cls,root,split,methods):
        cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gtroot),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
    n.dataset=dataset;_,matches=n.evaluate_tracking('full',p['methods'],cls,metrics)
    if p['phase']=='reference':
        ds=dataset(cls,out/'tracking/full/MOT17/trackers',layout['full'],p['methods'])
        evaluate_positions(out,ds,matches,p['methods'],layout['full'])
    base.save(out/'EVALUATION_COMPLETE.json',dict(native_whole_sequence_combination=True,independent_global_IDTP_check=True,GT_only_after_prediction_lock=True,position_diagnostics=p['phase']=='reference'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args().out)
