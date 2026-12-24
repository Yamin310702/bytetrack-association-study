"""Native full-sequence CLEAR/Identity/HOTA. Run only after predictions are locked."""
from pathlib import Path
import argparse,json,hashlib,configparser
import native_metrics_portable as n

ROOT=Path(__file__).resolve().parent.parent

def evaluate(out):
    out=Path(out).resolve();done=json.loads((out/'COMPLETE.json').read_text())
    assert done['predictions_locked_before_GT']
    for f in done['files']:assert n.digest(out/f['path'])==f['sha256']
    plan=json.loads((out/'STARTED.json').read_text());assert n.digest(out/'STARTED.json')==json.loads((out/'plan_lock.json').read_text())['plan_sha256']
    layout=json.loads((out/'layout.json').read_text())
    gtroot=out/'evaluation_GT'
    for seq,info in layout['full'].items():
        dest=gtroot/seq/'gt/gt.txt';dest.parent.mkdir(parents=True,exist_ok=True)
        lines=[s for s in (ROOT/'data'/seq/'gt/gt.txt').read_text().splitlines() if s.strip() and int(float(s.split(',')[0]))<=info['validation_frames']]
        dest.write_text('\n'.join(lines)+'\n')
        cfg=configparser.ConfigParser();cfg.read(ROOT/'data'/seq/'seqinfo.ini');cfg['Sequence']['seqLength']=str(info['validation_frames'])
        with (dest.parent.parent/'seqinfo.ini').open('w') as f:cfg.write(f)
    n.OUT=out;n.LAYOUT={'splits':layout}
    cls,metrics=n.modules()
    def dataset(cls,root,split,methods):
        cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gtroot),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()})
        return cls(cfg)
    n.dataset=dataset
    n.evaluate_tracking('full',plan['methods'],cls,metrics)
    n.save(out/'EVALUATION_COMPLETE.json',dict(native_whole_sequence_combination=True,independent_global_IDTP_check=True,GT_forward=False,training=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);evaluate(p.parse_args().out)
