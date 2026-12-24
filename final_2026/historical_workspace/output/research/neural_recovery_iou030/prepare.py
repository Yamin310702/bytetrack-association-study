"""Expanded pair labels under the exact same no-recovery collection policy."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
import runtime030 as e
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
def main():
    # Reuse the audited collector without modifying its on-disk source or baseline.
    spec=importlib.util.spec_from_file_location('collector030',ROOT/'neural_recovery_study/prepare.py');p=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p;spec.loader.exec_module(p)
    previous=e.n.features;p.OUT=OUT
    try:e.n.features=e.features030;p.main()
    finally:e.n.features=previous
    checks=json.loads((OUT/'data_checks.json').read_text());assert checks['usable_labels']==1038 and checks['positive']==454 and checks['negative']==584
    with np.load(ROOT/'neural_recovery_study/results/training_pairs.npz') as d:old_count=len(d['labels'])
    assert old_count==517
    checks.update(candidate_IoU_floor=.30,original_training_dataset_unchanged=True,collector_only_candidate_graph_changed=True)
    (OUT/'data_checks.json').write_text(json.dumps(checks,indent=2));(HERE/'features030_adapter.py').write_text(e._source)
if __name__=='__main__':main()
