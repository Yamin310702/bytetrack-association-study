"""Repair IDF1 only, keeping the original predictions and other metric columns."""
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("birth_metric_helpers", HERE/"run_study.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
from identity_safe import evaluate


def controls(metrics):
    # Safe form of the exact official padded-cost algorithm for cross-checks.
    loader = sys.modules["run"].load_module
    def patch(code):
        before = "        match_rows, match_cols = linear_sum_assignment(fn_mat + fp_mat)"
        assert code.count(before) == 1
        return code.replace(before, "        assignment_cost = np.empty_like(fn_mat)\n"
            "        np.add(fn_mat, fp_mat, out=assignment_cost)\n"
            "        match_rows, match_cols = linear_sum_assignment(assignment_cost)")
    module = loader("trackeval.metrics.safe_padded_identity", m.study.EVALUATOR/"trackeval/metrics/identity.py", patch)
    safe = module.Identity(dict(PRINT_CONFIG=False))
    rng = np.random.default_rng(42)
    for ng, nt in ((2, 3), (5, 2), (50, 500)):
        d = dict(num_gt_ids=ng, num_tracker_ids=nt, gt_ids=[], tracker_ids=[], similarity_scores=[])
        for _ in range(5):
            d["gt_ids"].append(np.arange(ng)); d["tracker_ids"].append(np.arange(nt))
            d["similarity_scores"].append(rng.random((ng, nt)))
        d.update(num_gt_dets=ng*5, num_tracker_dets=nt*5)
        a, b = safe.eval_sequence(d), evaluate(d)
        assert all(abs(a[k]-b[k]) < 1e-10 for k in b), (a, b)
    return safe


def audit(label, benchmark, root, tracker_root, input_metrics, output):
    cls, metrics = m.study.evaluator_modules(m.study.EVALUATOR)
    safe = controls(metrics)
    rows = [dict(r) for r in csv.DictReader(input_metrics.open())]
    scenes = {r["sequence"] for r in rows if r["sequence"] != "COMBINED_SEQ"}
    infos = {i["name"]: i for b, _, items in m.datasets() if b == benchmark for i in items}
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    cfg = cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(root/"gt"), TRACKERS_FOLDER=str(tracker_root), TRACKERS_TO_EVAL=variants,
               BENCHMARK=benchmark, SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True, DO_PREPROC=True,
               PRINT_CONFIG=False, SEQ_INFO={s: infos[s]["frames"] for s in scenes})
    dataset = cls(cfg)
    values, changes, checks = {}, [], []
    for variant in variants:
        totals = defaultdict(int)
        for scene in sorted(scenes):
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, scene), "pedestrian")
            result = evaluate(data)
            # Cross-check against safe official padded calculation on one real
            # large-enough prediction file, in addition to three synthetic sizes.
            if variant == variants[0] and scene == sorted(scenes)[0]:
                reference = safe.eval_sequence(data)
                assert all(abs(reference[k]-result[k]) < 1e-10 for k in result)
                checks.append(scene)
            values[scene, variant] = result
            for k in ("IDTP", "IDFN", "IDFP"):
                totals[k] += result[k]
        values["COMBINED_SEQ", variant] = safe._compute_final_fields(dict(totals))
        print(label, benchmark, variant, "identity audit complete", flush=True)
    for row in rows:
        v = values[row["sequence"], row["variant"]]
        row["benchmark"] = benchmark
        old = float(row["IDF1"])
        row.update(IDF1=100*v["IDF1"], IDTP=v["IDTP"], IDFN=v["IDFN"], IDFP=v["IDFP"])
        if abs(old-row["IDF1"]) > 1e-8:
            changes.append(dict(source=label, benchmark=benchmark, sequence=row["sequence"], variant=row["variant"], old_IDF1=old, corrected_IDF1=row["IDF1"]))
    m.study.write_rows(output, rows)
    return rows, changes


def main():
    root = HERE/"results"
    archived = root/"before_identity_audit"
    archived.mkdir(exist_ok=True)
    for name in ("metrics.csv", "combined_metrics.csv", "checks.json"):
        original = root/name
        if not (archived/name).exists():
            (archived/name).write_bytes(original.read_bytes())
    allrows, changes = [], []
    old_rows = list(csv.DictReader((archived/"metrics.csv").open()))
    for benchmark, source, infos in m.datasets():
        temporary = archived/(benchmark+"_metrics.csv")
        m.study.write_rows(temporary, [r for r in old_rows if r["benchmark"] == benchmark])
        rows, delta = audit("persistent_birth", benchmark, source, root/benchmark/"trackers", temporary, root/(benchmark+"_audited.csv"))
        allrows.extend(rows); changes.extend(delta)
    m.study.write_rows(root/"metrics.csv", allrows)
    m.study.write_rows(root/"combined_metrics.csv", [r for r in allrows if r["sequence"] == "COMBINED_SEQ"])
    # Reaudit the four previous noise-study methods to keep baseline comparisons valid.
    priorrows = []
    for benchmark, source, infos in m.datasets():
        previous = m.PROJECT/"context_noise_study" if benchmark == "MOT17" else m.PROJECT/"external_validation/results"
        rows, delta = audit("previous_four_methods", benchmark, source, previous/"trackers", previous/"metrics.csv", root/(benchmark+"_previous_methods_audited.csv"))
        priorrows.extend(rows); changes.extend(delta)
    m.study.write_rows(root/"previous_methods_corrected.csv", priorrows)
    m.study.write_rows(root/"identity_corrections.csv", changes)
    checks = json.loads((root/"checks.json").read_text())
    checks.update(identity_audit_passed=True, original_idf1_values_superseded=True,
                  identity_method="Exact rectangular maximum potential-match assignment; cross-checked with safe official padded costs.",
                  correction_scope="IDF1 plus added IDTP/IDFN/IDFP columns only; all other metrics and predictions preserved.",
                  prior_methods_reaudited=True, changed_idf1_rows=len(changes))
    m.study.save_json(root/"checks.json", checks)
    print("IDF1 corrected rows:", len(changes))


if __name__ == "__main__":
    main()
