"""Native full-sequence metrics and independent global IDTP checks."""
from pathlib import Path
import sys,json,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
def main(phase):
 spec=importlib.util.spec_from_file_location('native127',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.OUT=OUT
 layout=json.loads((OUT/f'layout_{phase}.json').read_text());n.LAYOUT={'splits':{phase:layout}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(ROOT/'domain_boundary_override_v112/results/common_gt'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:r['validation_frames'] for s,r in split.items()});return cls(cfg)
 n.dataset=dataset;methods=['V82'] if phase=='mining' else json.loads((OUT/'methods.json').read_text());n.evaluate_tracking(phase,methods,cls,metrics);n.save(OUT/f'{phase}_evaluation_complete.json',dict(methods=methods,sequences=len(layout),native_combination=True,independent_IDTP_checks=len(methods)*len(layout)))
if __name__=='__main__':main(sys.argv[1])
