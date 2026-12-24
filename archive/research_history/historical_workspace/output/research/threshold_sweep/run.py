"""Five fixed low-score floors; isolated extension of the professor-aligned study."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'professor_aligned_study'
spec = importlib.util.spec_from_file_location('threshold_parent', PARENT/'run_study.py')
c = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = c
spec.loader.exec_module(c)
m = c.m
OUT = HERE/'results'
FLOORS = {'fixed010': .10, 'fixed012': .12, 'fixed0125': .125,
          'fixed013': .13, 'fixed015': .15}
ENDPOINTS = {'fixed010': 'iou010', 'fixed015': 'iou015'}

class FixedTracker(m.original.Tracker):
    def __init__(self, floor, fps):
        super().__init__('fixed-010', buffer=fps, birth_threshold=.60,
                         confirmation_floor=.60, low_recovery_gap=0)
        self.fixed_floor = floor

    def score_floor(self, track):
        return self.fixed_floor

def controls():
    box = np.array([100., 100., 140., 200.])
    for floor in FLOORS.values():
        for score, expected in ((floor-1e-6, False), (floor, True), (floor+1e-6, True)):
            t = FixedTracker(floor, 30)
            assert not t.update([m.original.Detection(box.copy(), .9)])
            assert t.update([m.original.Detection(box.copy(), .9)])
            assert bool(t.update([m.original.Detection(box.copy(), score)])) == expected
        t = FixedTracker(floor, 30)
        assert not any(t.update([m.original.Detection(box.copy(), .2)]) for _ in range(3))
    return True

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step', choices=['check', 'run'], default='run')
    args = p.parse_args()
    assert controls()
    m.verify_frozen_sources()
    inputs = m.datasets()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(thresholds=FLOORS, datasets={b: infos for b, _, infos in inputs},
        scope='All 7 MOT17 and 4 MOT20 training scenes; previously inspected development data, not held-out validation.',
        change='Only the fixed lower score floor in active-confirmed low association.',
        controls='Same cached YOLOX-S detections; high .60, high IoU .30, low IoU .50; unchanged Kalman Q/R and lifecycle; no extra motion gate, appearance, low births or gap recovery.',
        endpoints='All five trackers replayed. .10/.15 outputs must exactly equal previous professor-aligned exports; audited endpoint metrics reused after exact output checks.',
        identity='Existing audited rectangular potential-match evaluator.',
        sources={str(f): m.study.sha256(f) for f in (Path(__file__), PARENT/'run_study.py', m.PROJECT/'tracker.py', c.BASE/'run_corrected.py', c.BASE/'identity_safe.py')})
    plan = json.loads(json.dumps(plan))
    path = OUT/'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan, 'Protocol changed'
    else:
        m.study.save_json(path, plan)
    if args.step == 'check':
        print('PASS: threshold boundary and no-low-birth controls; all dataset metadata ready.', flush=True)
        return
    prior = list(csv.DictReader((PARENT/'results/metrics.csv').open()))
    allrows, exact, stages = [], {}, []
    for benchmark, root, infos in inputs:
        for info in infos:
            scene = info['name']
            cache = root/'cache'/(scene+'.npz')
            meta = json.loads(cache.with_suffix('.json').read_text())
            assert m.study.sha256(cache) == meta['cache_sha256']
            with np.load(cache) as d:
                boxes, offsets = d['boxes'], d['offsets']
            assert len(offsets) == info['frames']+1
            for name, floor in FLOORS.items():
                target = OUT/benchmark/'trackers'/name/'data'/(scene+'.txt')
                target.parent.mkdir(parents=True, exist_ok=True)
                tracker = FixedTracker(floor, info['fps'])
                rows = []
                high = low = 0
                for frame, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
                    obs = tracker.update([m.original.Detection(x[:4].copy(), float(x[4])) for x in boxes[a:b]])
                    assert len({o.track_id for o in obs}) == len(obs)
                    assert len({id(o.detection) for o in obs}) == len(obs)
                    for o in obs:
                        x,y,r,bottom = o.detection.xyxy
                        rows.append([frame,o.track_id,x,y,r-x,bottom-y,o.detection.score,-1,-1,-1])
                        high += o.stage == 'high'
                        low += o.stage == 'low'
                with target.open('w', newline='') as f:
                    csv.writer(f).writerows(rows)
                m.study.save_json(target.with_suffix('.json'), dict(prediction_sha256=m.study.sha256(target), cache_sha256=meta['cache_sha256']))
                if name in ENDPOINTS:
                    old = PARENT/'results'/benchmark/'trackers'/ENDPOINTS[name]/'data'/(scene+'.txt')
                    assert target.read_bytes() == old.read_bytes(), (benchmark, scene, name)
                    exact[f'{benchmark}/{scene}/{name}'] = True
                stages.append(dict(benchmark=benchmark, sequence=scene, variant=name, threshold=floor, high_outputs=high, low_outputs=low))
            print(benchmark, scene, 'five thresholds replayed; endpoint exports exactly match', flush=True)
        m.VARIANTS = tuple(n for n in FLOORS if n not in ENDPOINTS)
        allrows.extend(c.evaluation.evaluate(OUT, benchmark, root, infos))
        for name, old in ENDPOINTS.items():
            for r in prior:
                if r['benchmark'] == benchmark and r['variant'] == old:
                    allrows.append(dict(r, variant=name))
        for r in allrows:
            r['threshold'] = FLOORS[r['variant']]
        c.write(OUT/'metrics.csv', allrows)
        c.write(OUT/'combined_metrics.csv', [r for r in allrows if r['sequence']=='COMBINED_SEQ'])
        c.write(OUT/'stage_counts.csv', stages)
    assert len(allrows) == 65
    for r in allrows:
        assert 0 <= float(r['IDF1']) <= 100 and 0 <= float(r['HOTA']) <= 100
        assert np.isclose(float(r['IDF1']), 200*int(r['IDTP'])/(2*int(r['IDTP'])+int(r['IDFP'])+int(r['IDFN'])))
    m.verify_frozen_sources()
    m.study.save_json(OUT/'checks.json', dict(boundary_controls=True, endpoint_exports_exact=exact,
        audited_identity=True, unique_outputs=True, frozen_sources_unchanged=True,
        metric_rows=len(allrows), combined_rows=10, all_five_thresholds_replayed=True))
    for r in allrows:
        if r['sequence']=='COMBINED_SEQ':
            print(r, flush=True)

if __name__ == '__main__':
    main()
