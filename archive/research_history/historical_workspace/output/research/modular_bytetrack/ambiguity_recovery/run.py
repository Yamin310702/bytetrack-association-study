"""Frozen YOLOv8n cache: E0 vs gap1 vs two-sided-margin gap1.
All seven scenes are development data. Fixed margin .10; no GT runtime inputs.
"""
import csv, hashlib, json, sys, time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ROOT = PROJECT.parent
OUT = HERE / 'results'
SOURCE = PROJECT / 'yolov8n_study/results'
sys.path.insert(0, str(PROJECT))
from recovery_tracker import Tracker, Config
sys.path.insert(0, str(ROOT / 'neural_recovery_reid'))
import reid_runtime as context
c = context.c
METHODS = {
    'E0_control': dict(low_recovery_gap=0),
    'E1_gap1': dict(low_recovery_gap=1),
    'E2_margin010': dict(low_recovery_gap=1, recovery_margin=.10),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    assert json.loads((HERE / 'test_checks.json').read_text())
    split = json.loads((c.ARCHIVE / 'split_info.json').read_text())
    core = [PROJECT / f for f in ['modular_tracker.py', 'assignment.py', 'kalman.py']]
    source_hashes = {str(p): sha(p) for p in core + [Path(__file__), HERE / 'recovery_tracker.py', HERE / 'ambiguity.py']}
    plan = dict(date='2026-11-28', methods=METHODS, fixed=asdict(Config()),
                detector='Frozen YOLOv8n COCO cache from yolov8n_study, no inference rerun or training',
                gap='frame-last_seen-1; extra lost-low recovery after original active-low stage; gap1 only',
                margin='IoU minus maximum OTHER IoU in row AND column >=.10; include sub-gate competitors; absent rival=0; filter before Hungarian',
                scope='7 previously inspected MOT17 half-validation windows / 2652 frames; exploratory development, no independent validation or significance claim',
                unchanged='High stage, active-low stage, tentative confirmation, births, Kalman, buffer=sourceFPS, raw output geometry, evaluator',
                GT='Offline evaluation only; never supplied to tracker or margin rule',
                source_sha256=source_hashes,
                outcome_caveat='Previous owner is last CLEAR-matched GT for this track; same_previous_GT is local consistency, not proof of globally correct identity. CLEAR_FP/ignored separated. Output-gap buckets are not annotated occlusion durations.')
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2))
    events, candidates, inventory, exact = [], [], [], {}
    for scene, info in split.items():
        cache = SOURCE / 'cache' / (scene + '.npz')
        meta = json.loads(cache.with_suffix('.json').read_text())
        assert sha(cache) == meta['cache_sha256']
        with np.load(cache) as f:
            boxes, offsets = f['boxes'].copy(), f['offsets'].copy()
        assert len(offsets) == info['validation_frames'] + 1
        frozen = boxes.copy()
        inventory.append(dict(sequence=scene, frames=len(offsets)-1, cache_sha256=sha(cache)))
        for method, options in METHODS.items():
            tracker = Tracker(Config(**options, max_missed=info['fps']))
            rows = []
            for aa, zz in zip(offsets[:-1], offsets[1:], strict=True):
                for frame, tid, x, y, right, bottom, score in tracker.update(boxes[aa:zz]):
                    rows.append([frame, tid, x, y, right-x, bottom-y, score, -1, -1, -1])
            assert np.array_equal(boxes, frozen)
            path = OUT / 'MOT17/trackers' / method / 'data' / (scene + '.txt')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('w', newline='') as f: csv.writer(f).writerows(rows)
            if method == 'E0_control':
                reference = SOURCE / 'MOT17/trackers/D_two_stage/data' / (scene + '.txt')
                assert path.read_bytes() == reference.read_bytes(), scene
                exact[scene] = True
            events.extend(dict(sequence=scene, variant=method, **q) for q in tracker.events)
            candidates.extend(dict(sequence=scene, variant=method, **q) for q in tracker.recovery_candidates)
            print(scene, method, 'outputs', len(rows), 'extra recoveries', sum(q['stage']=='recovery' for q in tracker.events), flush=True)
    write(OUT / 'events.csv', events)
    write(OUT / 'candidate_margins.csv', candidates)
    write(OUT / 'cache_inventory.csv', inventory)
    evaluate(split, events)
    assert all(sha(p) == source_hashes[str(p)] for p in core)
    (OUT / 'checks.json').write_text(json.dumps(dict(all7_E0_exports_byte_exact=exact,
        core_sources_unchanged=True, detections_unchanged=True, same_inputs_all3=True,
        no_GT_runtime=True, scene_metrics_reproduce_E0=True, development_only=True), indent=2))


def evaluate(split, events):
    cls, metrics = c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg = cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(c.OUT / 'common_gt'), TRACKERS_FOLDER=str(OUT / 'MOT17/trackers'),
               TRACKERS_TO_EVAL=list(METHODS), BENCHMARK='MOT17', SPLIT_TO_EVAL='train',
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={s: q['validation_frames'] for s, q in split.items()})
    ds = cls(cfg)
    rows, outcomes, switches, relinks = [], [], [], []
    original = list(csv.DictReader((SOURCE / 'metrics.csv').open()))
    for method in METHODS:
        result = {m.get_name(): {} for m in metrics}
        for scene, info in split.items():
            data = ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method, scene), 'pedestrian')
            hits = []
            metrics[0].observe_match = lambda f,t,g,v,sw: hits.append((int(f),int(t),int(g),float(v),bool(sw)))
            result['CLEAR'][scene] = metrics[0].eval_sequence(data)
            result['HOTA'][scene] = metrics[1].eval_sequence(data)
            result['Identity'][scene] = c.c.evaluation.identity_evaluate(data)
            byframe = defaultdict(list)
            for f,t,g,v,sw in hits: byframe[f].append((t,g,v,sw))
            extra = defaultdict(list)
            for e in events:
                if e['sequence']==scene and e['variant']==method and e['stage']=='recovery': extra[e['frame']].append(e)
            owners, previous_gt = {}, {}
            for frame in range(1, info['validation_frames']+1):
                matched = {t:(g,v,sw) for t,g,v,sw in byframe[frame]}
                retained = set(data['original_tracker_ids'][frame-1])
                for e in extra[frame]:
                    tid=e['track_id']; old=owners.get(tid); hit=matched.get(tid)
                    label=('ignored' if tid not in retained else 'CLEAR_FP' if hit is None else
                           'unanchored_TP' if old is None else 'same_previous_GT' if old[0]==hit[0] else 'cross_GT_owner_change')
                    outcomes.append(dict(e, original_frame=info['first_original_frame']+frame-1,
                        outcome=label, previous_GT=old[0] if old else '',
                        previous_owner_frame=old[1] if old else '', current_GT=hit[0] if hit else '',
                        current_IDSW=hit[2] if hit else ''))
                for tid,gid,ov,sw in byframe[frame]:
                    previous = previous_gt.get(gid)
                    if previous:
                        gap = frame-previous[1]-1
                        if gap>0:
                            relinks.append(dict(sequence=scene,variant=method,gt_id=gid,frame=frame,
                                output_gap=gap,previous_track_id=previous[0],new_track_id=tid,
                                same_ID=previous[0]==tid,
                                caveat='matched-output gap, not annotated occlusion; entirely missed returns excluded'))
                    if sw:
                        switches.append(dict(sequence=scene,variant=method,frame=frame,
                            original_frame=info['first_original_frame']+frame-1,gt_id=gid,
                            previous_track_id=previous[0],new_track_id=tid,
                            frames_between_matches=frame-previous[1]-1,box_GT_IoU=ov))
                    previous_gt[gid]=(tid,frame); owners[tid]=(gid,frame)
            assert sum(x[4] for x in hits)==result['CLEAR'][scene]['IDSW']
            print(scene, method, 'evaluated', flush=True)
        for m in metrics: result[m.get_name()]['COMBINED_SEQ']=m.combine_sequences(result[m.get_name()])
        for scene in list(split)+['COMBINED_SEQ']:
            clear,hota,identity=(result[n][scene] for n in ['CLEAR','HOTA','Identity'])
            row=dict(sequence=scene,variant=method,FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),
                IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),MOTA=100*float(clear['MOTA']),
                IDF1=100*float(identity['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),
                IDTP=int(identity['IDTP']),IDFP=int(identity['IDFP']),IDFN=int(identity['IDFN']))
            if method=='E0_control':
                ref=next(q for q in original if q['sequence']==scene and q['variant']=='D_two_stage')
                for key in ['FP','FN','IDSW','Frag','IDF1','HOTA','IDTP','IDFP','IDFN']:
                    assert abs(float(ref[key])-row[key])<1e-8,(scene,key)
            rows.append(row)
    write(OUT / 'metrics.csv', rows)
    combined=[q for q in rows if q['sequence']=='COMBINED_SEQ']
    write(OUT / 'combined_metrics.csv', combined)
    write(OUT / 'recovery_outcomes.csv', outcomes)
    write(OUT / 'id_switch_events.csv', switches)
    write(OUT / 'matched_output_gap_returns.csv', relinks)
    summary=[]
    for method in METHODS:
        counts=Counter(q['outcome'] for q in outcomes if q['variant']==method)
        summary.append(dict(variant=method,selected=sum(counts.values()),**{k:counts[k] for k in
            ['same_previous_GT','cross_GT_owner_change','CLEAR_FP','unanchored_TP','ignored']}))
    write(OUT / 'recovery_summary.csv', summary)
    for q in combined: print(q, flush=True)


if __name__=='__main__':
    main()
