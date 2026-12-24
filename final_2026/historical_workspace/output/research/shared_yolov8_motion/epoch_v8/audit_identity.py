"""Independent max-overlap assignment check of unusually low IDF1 results."""
import study as s
from scipy.optimize import linear_sum_assignment
import json,csv
import numpy as np

def main():
    root=s.OUT/'tracking/validation'
    loader=s.base.prior.module('epoch_identity_audit_loader',s.base.ROOT/'stage2_score_experiment/run.py')
    cls,_=loader.evaluator_modules(s.base.ROOT/'custom_opencv_tracker/full_video_study/vendor')
    methods=['epoch0_reference','s20261202_e012_a000','s20261202_e012_a100','s20261203_e012_a100']
    cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(s.base.ROOT/'detector_pipeline_swap/results/common_gt'),
        TRACKERS_FOLDER=str(root/'MOT17/trackers'),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={k:v['validation_frames'] for k,v in s.split('validation').items()})
    ds=cls(cfg);rows=[]
    native=list(csv.DictReader((root/'metrics.csv').open()))
    for method in methods:
        for scene in s.split('validation'):
            d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian')
            counts=np.zeros((d['num_gt_ids'],d['num_tracker_ids']),int)
            for g,t,sim in zip(d['gt_ids'],d['tracker_ids'],d['similarity_scores']):
                gi,ti=np.nonzero(sim>=.5);np.add.at(counts,(g[gi],t[ti]),1)
            a,b=linear_sum_assignment(-counts);tp=int(counts[a,b].sum());f1=200*tp/max(d['num_gt_dets']+d['num_tracker_dets'],1)
            n=next(v for v in native if v['sequence']==scene and v['variant']==method)
            assert tp==int(n['IDTP']),(method,scene,tp,n['IDTP'])
            assert abs(f1-float(n['IDF1']))<1e-9
            rows.append(dict(method=method,scene=scene,independent_IDTP=tp,independent_IDF1=f1,native_exact=True))
    s.save(s.OUT/'independent_identity_checks.json',dict(independent_max_weight_overlap_matches_native=True,cases=rows))
    print('PASS: independent maximum-overlap identity assignment exactly matches native IDTP/IDF1 in all8audited cases.')
if __name__=='__main__':main()
