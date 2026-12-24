"""Check exported recovery decisions, fixed cohorts and all bootstrap intervals."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))
checks=json.loads((OUT/'analysis_checks.json').read_text());assert len(checks['unchanged_control_byte_exact'])==7 and all(checks['unchanged_control_byte_exact'].values())
infos=json.loads((HERE.parent/'official_controlled_comparison_review/split_info.json').read_text())
events=read('recovery_associations.csv');counts=Counter((r['sequence'],r['variant']) for r in events)
for r in read('recovery_counters.csv'):assert counts[r['sequence'],r['variant']]==int(r['selected'] or 0)
byfile=defaultdict(list)
for e in events:
    assert .1<=float(e['score'])<.6 and float(e['iou'])>=.5
    assert 1<=int(e['missed_frames'])<=(1 if e['variant']=='gap1_iou' else infos[e['sequence']]['fps'])
    assert float(e['mahalanobis_d2'])<=float(e['Rnorm_d2'])+1e-8
    if e['variant']=='buffer_maha':assert float(e['mahalanobis_d2'])<=float(e['gate_threshold'])+1e-10
    if e['variant']=='buffer_Rnorm':assert float(e['Rnorm_d2'])<=float(e['gate_threshold'])+1e-10
    byfile[e['sequence'],e['variant']].append(e)
for (scene,variant),ee in byfile.items():
    arr=np.loadtxt(OUT/'MOT17/trackers'/variant/'data'/(scene+'.txt'),delimiter=',',ndmin=2);lookup={(int(v[0]),int(v[1])):v for v in arr}
    for e in ee:
        q=lookup[int(e['frame']),int(e['track_id'])]
        geom=np.array([float(e[k]) for k in ['x1','y1','x2','y2']]);expected=np.array([geom[0],geom[1],geom[2]-geom[0],geom[3]-geom[1]])
        assert np.array_equal(q[2:6],expected) and q[6]==float(e['score'])
cohort=defaultdict(dict)
for q in read('relink_fixed_cohort.csv'):
    cohort[q['sequence'],q['kind'],q['gap_band']][q['variant']]=int(q['events'])
    assert int(q['events'])==sum(int(q.get(k) or 0) for k in ['same_ID','different_ID','no_post_match','no_anchor'])
for vv in cohort.values():assert len(vv)==6 and len(set(vv.values()))==1
keys=['FP','FN','IDSW','Frag','IDF1','HOTA','same_ID_recovery_pp']
with np.load(OUT/'bootstrap_draw_metrics.npz') as saved:
    for key in saved.files:assert saved[key].shape==(5000,7) and np.isfinite(saved[key]).all()
    for q in read('bootstrap_CI.csv'):
        col=keys.index(q['metric']);values=np.subtract(saved[q['variant']][:,col],saved['control'][:,col]);lo,hi=np.percentile(values,[2.5,97.5])
        assert abs(lo-float(q['CI_low']))<1e-10 and abs(hi-float(q['CI_high']))<1e-10
checks.update(recovery_event_outputs_exact=True,recovery_gap_score_IoU_gates_verified=True,paired_cohort_denominators_exact=True,all_bootstrap_quantiles_verified=True,recovery_selections_verified=len(events))
(OUT/'verification_checks.json').write_text(json.dumps(checks,indent=2))
print('PASS: all exported recovery decisions, score/gap/IoU/motion gates, paired cohort denominators and bootstrap intervals verified.')
