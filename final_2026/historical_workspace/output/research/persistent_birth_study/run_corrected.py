"""Rerun the unchanged tracking experiment using audited identity evaluation."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("persistent_historical_runner", HERE/"run_study.py")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
from identity_safe import evaluate as identity_evaluate


def evaluate(output, benchmark, root, infos):
    cls, metrics = m.study.evaluator_modules(m.study.EVALUATOR)
    base = type(metrics[2])
    class SafeIdentity(base):
        def eval_sequence(self, data):
            return identity_evaluate(data, self.threshold)
        @staticmethod
        def get_name():
            return "Identity"
    metrics = list(metrics)
    metrics[2] = SafeIdentity(dict(PRINT_CONFIG=False))
    cfg = cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(root/"gt"), TRACKERS_FOLDER=str(output/benchmark/"trackers"),
               TRACKERS_TO_EVAL=list(m.VARIANTS), BENCHMARK=benchmark, SPLIT_TO_EVAL="train",
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={i["name"]: i["frames"] for i in infos})
    dataset = cls(cfg)
    refs = {(r["sequence"], r["variant"]): r for r in csv.DictReader((root/"metrics.csv").open())}
    corrected = {(r["sequence"], r["variant"]): r for r in csv.DictReader((HERE/"results"/(benchmark+"_previous_methods_audited.csv")).open())}
    full_scope = {i["name"] for i in infos} == {scene for scene, variant in refs if scene != "COMBINED_SEQ"}
    rows = []
    for variant in m.VARIANTS:
        results = {metric.get_name(): {} for metric in metrics}
        coverage = {}
        for info in infos:
            scene = info["name"]
            path = output/benchmark/"trackers"/variant/"data"/(scene+".txt")
            record = json.loads(path.with_suffix(".json").read_text())
            assert m.study.sha256(path) == record["prediction_sha256"]
            assert m.study.sha256(root/"cache"/(scene+".npz")) == record["cache_sha256"]
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(variant, scene), "pedestrian")
            gt = np.loadtxt(root/"gt"/scene/"gt/gt.txt", delimiter=",", ndmin=2)
            low = {(int(r[0]), int(r[1])) for r in gt if r[6] != 0 and r[7] == 1 and r[8] < .3}
            hits = set()
            metrics[0].observe_match = lambda f,t,g,i,s: hits.add((f,g)) if (f,g) in low else None
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            coverage[scene] = (len(low), len(hits))
            print(benchmark, variant, scene, "audited evaluation complete", flush=True)
        for metric in metrics:
            per_scene = results[metric.get_name()]
            per_scene["COMBINED_SEQ"] = metric.combine_sequences(per_scene)
        coverage["COMBINED_SEQ"] = tuple(map(sum, zip(*coverage.values())))
        for scene, (total, hits) in coverage.items():
            c,h,i = (results[n][scene] for n in ("CLEAR", "HOTA", "Identity"))
            row = dict(benchmark=benchmark, sequence=scene, variant=variant,
                FP=int(c["CLR_FP"]), FN=int(c["CLR_FN"]), IDSW=int(c["IDSW"]), Frag=int(c["Frag"]),
                IDF1=100*float(i["IDF1"]), HOTA=100*float(np.mean(h["HOTA"])),
                low_visibility_gt=total, low_visibility_matched=hits,
                low_visibility_recall_pct=100*hits/total if total else None,
                IDTP=int(i["IDTP"]), IDFN=int(i["IDFN"]), IDFP=int(i["IDFP"]))
            if variant == "recover_gap1" and (scene != "COMBINED_SEQ" or full_scope):
                for key in row:
                    if key in ("benchmark", "sequence", "variant"):
                        continue
                    reference = corrected[scene, variant] if key in ("IDF1", "IDTP", "IDFN", "IDFP") else refs[scene, variant]
                    assert abs(float(reference[key])-row[key]) < 1e-8, (benchmark, scene, key)
            rows.append(row)
    return rows


if __name__ == "__main__":
    m.evaluate = evaluate
    m.main()
    # Main's check file describes the original comparison controls. Attach the
    # evaluation amendment explicitly; the tracking plan remains unchanged.
    if "--step" not in sys.argv or sys.argv[sys.argv.index("--step")+1] == "run":
        output = Path(sys.argv[sys.argv.index("--output")+1]) if "--output" in sys.argv else HERE/"results"
        path = output/"checks.json"
        checks = json.loads(path.read_text())
        checks.update(identity_audit_passed=True, original_idf1_values_superseded=True,
                      identity_method="Exact rectangular potential-match assignment, validated against safe official padded assignment.",
                      correction_scope="Same tracking plan; identity evaluator corrected for observed large-array mutation.")
        m.study.save_json(path, checks)
