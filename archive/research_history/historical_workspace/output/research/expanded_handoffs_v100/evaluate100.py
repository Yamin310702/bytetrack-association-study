from pathlib import Path
import json,hashlib,importlib.util,argparse
q=argparse.ArgumentParser();q.add_argument('--phase',choices=['mining','oof','external'],required=True);phase=q.parse_args().phase;H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/f'{phase}_complete.json').read_text());cfg=json.loads((P/'data_plan.json').read_text())
for f in p['predictions']:assert hashlib.sha256(Path(f['path']).read_bytes()).hexdigest()==f['sha256']
spec=importlib.util.spec_from_file_location('native100',H.parent/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=P;n.LAYOUT={'splits':{phase:json.loads((P/f'{phase}_layout.json').read_text())}};cls,metrics=n.modules()
def dataset(cls,root,split,methods):
 gt=Path(cfg['training_GT_root']) if phase!='external' else Path(json.loads((H.parent/'frozen_validation_v96/results/plan.json').read_text())['data_root'])/'train';config=cls.get_default_dataset_config();config.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=phase!='external',PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(config)
n.dataset=dataset;n.evaluate_tracking(phase,p['methods'],cls,metrics)
