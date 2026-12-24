"""Run one prespecified persistence experiment on shared MOT17/MOT20 caches."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "custom_opencv_tracker"
sys.path.insert(0, str(PROJECT))
import all_scenes as study
import tracker as original
from tracker_variant import create, VARIANTS


def software_controls():
    box = np.array([100., 100., 140., 220.])
    def replay(variant, scores, shifted=False):
        tracker = create(variant, 25)
        outputs = []
        for frame, score in enumerate(scores):
            b = box + (np.array([300., 0., 300., 0.]) if shifted and frame == 1 else 0)
            out = tracker.update([] if score is None else [original.Detection(b.copy(), score)])
            assert len({id(o.detection) for o in out}) == len(out)
            outputs.append(out)
        return outputs
    for name in ("recover_gap1", "birth015_highconfirm"):
        assert not any(replay(name, [.2]*5))
    assert [len(o) for o in replay("persistent2", [.2]*4)] == [0, 1, 1, 1]
    assert [len(o) for o in replay("persistent3", [.2]*4)] == [0, 0, 1, 1]
    assert not replay("persistent3", [.2, .2, None, .2, .2])[-1]
    assert not replay("persistent3", [.2]*3, shifted=True)[-1]
    # A high hit must not bypass the three-hit requirement for a low-born track.
    assert [len(o) for o in replay("persistent3", [.2, .9, .9])] == [0, 0, 1]
    # Originally high-born tracks keep the original high confirmation rule.
    for name in VARIANTS:
        assert not replay(name, [.9, .2])[-1]
        assert replay(name, [.9, .9])[-1]
    assert not any(replay("persistent3", [.14]*4))
    # Independent source-control comparison, including low births and high matches.
    rng = np.random.default_rng(20261122)
    candidate = create("birth015_highconfirm", 25)
    plain = original.Tracker("adaptive", buffer=25, birth_threshold=.15, low_recovery_gap=1)
    for _ in range(100):
        detections = [original.Detection(box+np.r_[xy, xy], float(score))
                      for xy, score in zip(rng.normal(0, 5, (3, 2)), rng.choice([.12, .2, .5, .9], 3))]
        a, b = candidate.update(detections), plain.update(detections)
        assert [(o.track_id, id(o.detection), o.stage) for o in a] == [(o.track_id, id(o.detection), o.stage) for o in b]
    return True


def datasets():
    mot17 = PROJECT / "all_scenes_results"
    infos17 = [study.scene_info(Path.home()/"Downloads/MOT17/train", n, None) for n in study.SCENE_NUMBERS]
    mot20 = PROJECT / "external_validation/results"
    infos20 = json.loads((mot20 / "input_inventory.json").read_text())
    return [("MOT17", mot17, infos17), ("MOT20", mot20, infos20)]


def verify_frozen_sources():
    frozen = json.loads((PROJECT / "external_validation/results/frozen_plan.json").read_text())
    for relative, digest in frozen["sources"].items():
        path = PROJECT / "models/object_detection_yolox_2022nov.onnx" if relative == "model" else PROJECT.parent / relative
        assert study.sha256(path) == digest, f"Frozen source changed: {path}"


def replay(output, benchmark, root, infos):
    checks, stage_rows = {}, []
    for info in infos:
        scene = info["name"]
        cache_path = root / "cache" / (scene+".npz")
        metadata = json.loads(cache_path.with_suffix(".json").read_text())
        assert study.sha256(cache_path) == metadata["cache_sha256"]
        with np.load(cache_path) as saved:
            boxes, offsets = saved["boxes"], saved["offsets"]
        assert len(offsets) == info["frames"]+1
        for variant in VARIANTS:
            tracker = create(variant, info["fps"])
            rows, stages = [], Counter()
            # Compare the threshold-only adapter to the actual unmodified class.
            control = original.Tracker("adaptive", buffer=info["fps"], low_recovery_gap=1,
                                       birth_threshold=.15) if variant == "birth015_highconfirm" else None
            for frame, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True), 1):
                detections = [original.Detection(d[:4], float(d[4])) for d in boxes[start:end]]
                obs = tracker.update(detections)
                if control is not None:
                    reference = control.update(detections)
                    assert [(o.track_id, id(o.detection), o.stage) for o in obs] == [(o.track_id, id(o.detection), o.stage) for o in reference]
                assert len({o.track_id for o in obs}) == len(obs)
                assert len({id(o.detection) for o in obs}) == len(obs)
                for o in obs:
                    x, y, r, b = o.detection.xyxy
                    rows.append([frame, o.track_id, x, y, r-x, b-y, o.detection.score, -1, -1, -1])
                    stages[o.stage] += 1
            path = output / benchmark / "trackers" / variant / "data" / (scene+".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows)
            study.save_json(path.with_suffix(".json"), dict(prediction_sha256=study.sha256(path), cache_sha256=metadata["cache_sha256"]))
            if variant == "recover_gap1":
                previous = np.loadtxt(root / "trackers/recover_gap1/data" / (scene+".txt"), delimiter=",", ndmin=2)
                assert np.array_equal(np.asarray(rows), previous)
                checks[scene] = True
            stage_rows.append(dict(benchmark=benchmark, sequence=scene, variant=variant,
                                   outputs=len(rows), created_tracks=tracker.next_id-1,
                                   **{k: stages[k] for k in ("high", "low", "confirmation", "recovery")}))
        print(benchmark, scene, "four variants tracked; both controls matched", flush=True)
    return checks, stage_rows


def evaluate(output, benchmark, root, infos):
    dataset_class, metrics = study.evaluator_modules(study.EVALUATOR)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(root / "gt"), TRACKERS_FOLDER=str(output / benchmark / "trackers"),
               TRACKERS_TO_EVAL=list(VARIANTS), BENCHMARK=benchmark, SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={i["name"]: i["frames"] for i in infos})
    dataset = dataset_class(cfg)
    refs = {(r["sequence"], r["variant"]): r for r in csv.DictReader((root/"metrics.csv").open())}
    rows = []
    for variant in VARIANTS:
        results = {m.get_name(): {} for m in metrics}
        coverage = {}
        for info in infos:
            scene = info["name"]
            path = output / benchmark / "trackers" / variant / "data" / (scene+".txt")
            record = json.loads(path.with_suffix(".json").read_text())
            assert study.sha256(path) == record["prediction_sha256"]
            assert study.sha256(root/"cache"/(scene+".npz")) == record["cache_sha256"]
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, scene), "pedestrian")
            gt = np.loadtxt(root / "gt" / scene / "gt/gt.txt", delimiter=",", ndmin=2)
            low = {(int(r[0]), int(r[1])) for r in gt if r[6] != 0 and r[7] == 1 and r[8] < .3}
            hits = set()
            metrics[0].observe_match = lambda f, t, g, i, s: hits.add((f, g)) if (f, g) in low else None
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            coverage[scene] = (len(low), len(hits))
        for metric in metrics:
            per_scene = results[metric.get_name()]
            per_scene["COMBINED_SEQ"] = metric.combine_sequences(per_scene)
        coverage["COMBINED_SEQ"] = tuple(map(sum, zip(*coverage.values())))
        for scene, (total, hits) in coverage.items():
            c, h, i = (results[k][scene] for k in ("CLEAR", "HOTA", "Identity"))
            row = dict(benchmark=benchmark, sequence=scene, variant=variant,
                       FP=int(c["CLR_FP"]), FN=int(c["CLR_FN"]), IDSW=int(c["IDSW"]), Frag=int(c["Frag"]),
                       IDF1=100*float(i["IDF1"]), HOTA=100*float(np.mean(h["HOTA"])),
                       low_visibility_gt=total, low_visibility_matched=hits,
                       low_visibility_recall_pct=100*hits/total if total else None)
            if variant == "recover_gap1":
                old = refs[scene, variant]
                assert all(abs(float(old[k])-row[k]) < 1e-8 for k in row if k not in ("benchmark", "sequence", "variant"))
            rows.append(row)
        print(benchmark, variant, "evaluated", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=("check", "run"), default="run")
    parser.add_argument("--output", type=Path, default=HERE/"results")
    args = parser.parse_args()
    assert software_controls()
    verify_frozen_sources()
    inputs = datasets()
    args.output.mkdir(exist_ok=True, parents=True)
    plan = dict(variants=list(VARIANTS), birth_floor=.15, low_confirmation_iou=.50,
                low_birth_hits={"persistent2": 2, "persistent3": 3},
                high_birth_confirmation="Unchanged: needs a second high-score hit; low confirmations only apply to low-born tracks.",
                pending_tracks="Require consecutive frames; discard after any missed frame. No retrospective outputs.",
                matching="Original matching order and gates; low-born pending tracks participate in first-stage high matching, so competition with established tracks is possible.",
                retained_parameters="Base R, adaptive floor, high gate .30, active/recovery low gate .50, one missed frame recovery, one-second track buffer.",
                rationale=".15 is an existing adaptive floor; two-hit control versus one three-hit setting. No parameter sweep.",
                comparisons="Baseline vs threshold-only; threshold-only vs low-score confirmation; persistent2 vs persistent3 isolates required-hit duration.",
                scope="Both MOT17 and MOT20 have already been inspected. All new results are development experiments, not independent validation.",
                frames={name: sum(i["frames"] for i in infos) for name, _, infos in inputs},
                sources={p.name: study.sha256(p) for p in (Path(__file__), HERE/"tracker_variant.py", PROJECT/"tracker.py")})
    plan_path = args.output/"plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        previous.pop("created_utc", None)
        assert previous == plan, "Experiment changed; use a separate output directory."
    else:
        study.save_json(plan_path, dict(created_utc=datetime.now(timezone.utc).isoformat(), **plan))
    if args.step == "check":
        print("Mechanism controls and frozen sources passed. Ready for 14,247 frames across eleven scenes.")
        return
    all_rows, stages, controls = [], [], {}
    for benchmark, root, infos in inputs:
        controls[benchmark], local_stages = replay(args.output, benchmark, root, infos)
        stages.extend(local_stages)
        local_rows = evaluate(args.output, benchmark, root, infos)
        all_rows.extend(local_rows)
        study.write_rows(args.output/"metrics.csv", all_rows)
        study.write_rows(args.output/"combined_metrics.csv", [r for r in all_rows if r["sequence"] == "COMBINED_SEQ"])
        study.write_rows(args.output/"stages.csv", stages)
    verify_frozen_sources()
    study.save_json(args.output/"checks.json", dict(software_controls=True, baseline_prediction_replays=controls,
        threshold_only_adapter_matches_original=True, baseline_metric_rows_identical=13,
        unique_detection_and_track_outputs=True, frozen_original_sources_unchanged=True))
    for row in all_rows:
        if row["sequence"] == "COMBINED_SEQ":
            print(row)


if __name__ == "__main__":
    main()
