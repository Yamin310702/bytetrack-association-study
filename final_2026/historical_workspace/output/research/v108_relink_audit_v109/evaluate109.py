from pathlib import Path
import json,hashlib,importlib.util,argparse
q=argparse.ArgumentParser();q.add_argument('--phase',required=True);phase=q.parse_args().phase;H=Path(__file__).resolve().parent;P=H/'results';done=json.loads((P/f'{phase}_complete.json').read_text());plan=json.loads((P/'plan.json').read_text())
for r in done['predictions']:assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
spec=importlib.util.spec_from_file_location('native109',H.parent/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=P;n.LAYOUT={'splits':{phase:json.loads((P/f'{phase}_layout.json').read_text())}};cls,metrics=n.modules();training=phase=='gate_train';gt=Path(json.loads((H.parent/'protected_relink_v108/results/plan.json').read_text())['training_GT_root']) if training else Path(json.loads((H.parent/'frozen_validation_v96/results/plan.json').read_text())['data_root'])/'train'
def dataset(cls,root,split,methods):
 cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gt),TRACKERS_FOLDER=str(root),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=training,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
n.dataset=dataset;n.evaluate_tracking(phase,done['methods'],cls,metrics)
