"""Summarize the prespecified persistence trial, including all regressions."""
import csv
from collections import Counter
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"
os.environ.setdefault("MPLCONFIGDIR", str(HERE/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    rows = list(csv.DictReader((ROOT/"combined_metrics.csv").open()))
    details = list(csv.DictReader((ROOT/"metrics.csv").open()))
    checks = json.loads((ROOT/"checks.json").read_text())
    assert len(rows) == 8 and len(details) == 52
    assert checks["frozen_original_sources_unchanged"]
    assert checks["identity_audit_passed"], "Use audited IDF1 values only."
    variants = ("recover_gap1", "birth015_highconfirm", "persistent2", "persistent3")
    labels = ("Recovery", "Low birth +\nhigh confirm", "2 hits", "3 hits")
    fields = ("FP", "FN", "IDSW", "Frag", "IDF1", "HOTA", "low_visibility_matched")
    deltas, lifetimes, text = [], [], ["PERSISTENT LOW-SCORE BIRTH STUDY", "",
        "Development experiment: both MOT17 and MOT20 have already been inspected.",
        "Four prespecified methods; shared cached detections, base measurement noise and unchanged existing association gates.",
        "Baseline: recover_gap1. Threshold-only control: birth threshold .15, high-score confirmation .60.",
        "Persistent methods: low-born tracks require two or three consecutive matched observations; low confirmation floor .15, low IoU gate .50.",
        "High-born tracks keep their original high confirmation requirement. A high hit on a low-born track still counts toward the required total.",
        "Pending candidates discard after any missed frame. No retrospective box export.",
        "Original high-stage IoU .30 applies to high-score hits. Pending candidates can compete for high-score detections; they do not have guaranteed last priority.",
        "Noise scaling, long-gap recovery, appearance features and detector settings are not changed.", ""]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, benchmark in zip(axes, ("MOT17", "MOT20")):
        local = {r["variant"]: r for r in rows if r["benchmark"] == benchmark}
        base = local["recover_gap1"]
        text += [benchmark, "variant,FP,FN,IDSW,Frag,IDF1,HOTA,low_visibility_matched"]
        for variant in variants:
            r = local[variant]
            text.append(",".join([variant]+[r[k] for k in fields]))
            counts = Counter()
            for path in (ROOT/benchmark/"trackers"/variant/"data").glob("*.txt"):
                with path.open() as stream:
                    for entry in csv.reader(stream):
                        counts[path.stem, entry[1]] += 1
            life = dict(benchmark=benchmark, variant=variant, exported_track_ids=len(counts),
                        ids_with_at_most_3_exported_frames=sum(v <= 3 for v in counts.values()),
                        output_boxes=sum(counts.values()))
            lifetimes.append(life)
            text.append("  Exported IDs: "+str(life["exported_track_ids"])+"; IDs with <=3 exported frames: "+str(life["ids_with_at_most_3_exported_frames"]))
            if variant != "recover_gap1":
                delta = {k: float(r[k])-float(base[k]) for k in fields}
                deltas.append(dict(benchmark=benchmark, variant=variant, **delta))
                text.append("  Difference from recovery: "+", ".join(f"{k}={v:+.4f}" if k in ("IDF1", "HOTA") else f"{k}={v:+.0f}" for k, v in delta.items()))
        text += ["", "Persistent3 minus persistent2 (duration ablation):"]
        text.append(", ".join(f"{k}={float(local['persistent3'][k])-float(local['persistent2'][k]):+.4f}" for k in fields))
        text += ["", "Scene-level IDF1/HOTA changes from recovery:"]
        for scene in sorted({r["sequence"] for r in details if r["benchmark"] == benchmark and r["sequence"] != "COMBINED_SEQ"}):
            byvariant = {r["variant"]: r for r in details if r["benchmark"] == benchmark and r["sequence"] == scene}
            text.append(scene+": "+"; ".join(f"{v}: IDF1 {float(byvariant[v]['IDF1'])-float(byvariant['recover_gap1']['IDF1']):+.4f}, HOTA {float(byvariant[v]['HOTA'])-float(byvariant['recover_gap1']['HOTA']):+.4f}" for v in variants[1:]))
        text.append("")
        x = np.arange(4)
        for offset, key, color in ((-.18, "IDF1", "#18857e"), (.18, "HOTA", "#294c70")):
            values = [float(local[v][key]) for v in variants]
            bars = ax.bar(x+offset, values, .33, label=key, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set(xticks=x, xticklabels=labels, title=benchmark, ylabel="Score (higher is better)", ylim=(0, max(float(r[k]) for r in local.values() for k in ("IDF1", "HOTA"))*1.2))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend()
    fig.suptitle("Persistent low-score birth | development results", fontsize=16, weight="bold")
    fig.savefig(ROOT/"comparison.png", dpi=160)
    plt.close(fig)
    with (ROOT/"deltas.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(deltas[0]))
        writer.writeheader(); writer.writerows(deltas)
    with (ROOT/"track_lifetimes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(lifetimes[0]))
        writer.writeheader(); writer.writerows(lifetimes)
    text += ["Important IDF1 correction: the Python 3.14.3 / NumPy 1.26.4 environment was observed to mutate a large left operand during binary array addition. In the legacy identity evaluator this corrupted FN costs and could produce negative IDF1.",
        "IDF1 was recomputed on unchanged predictions using exact rectangular potential-match assignment. The result was cross-checked with an explicit-out safe version of the official padded-cost algorithm on synthetic and real data.",
        "Previous MOT17/MOT20 four-method IDF1 values were also audited; use previous_methods_corrected.csv instead of legacy IDF1 columns.",
        "All other metric columns were preserved. Raw pre-audit results are archived under before_identity_audit and are superseded.",
        "Official NumPy 1.26.4 supports Python 3.9-3.12: https://numpy.org/doc/stable/release/1.26.4-notes.html",
        "Verification: 11 baseline prediction arrays identical; baseline non-identity metrics unchanged; corrected baseline IDF1 matches the independently reaudited prior methods; threshold-only adapter matches the original class on every frame.",
        "Software controls cover hit count, one-frame interruption, spatial inconsistency, high-score bypass prevention, unchanged high-born confirmation, and unique output assignment.",
        "No statistical significance or unseen-data generalization is established. IDF1/HOTA gains must be reported with FP/FN/IDSW/Frag changes.",
        "Two-vs-three hits isolates the selected duration within this implementation. It does not establish an optimal duration.",
        "Short exported track IDs count outputs, not physical trajectories or exact fragments. More short IDs supports a churn diagnosis but does not identify the sole cause of metric changes.",
        "Future rule changes based on these results require fresh independent validation.", "",
        "Re-run from custom_opencv_tracker:",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../persistent_birth_study/run_corrected.py --step check",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../persistent_birth_study/run_corrected.py",
        "Results: ../persistent_birth_study/results/combined_metrics.csv and metrics.csv"]
    (ROOT/"report.txt").write_text("\n".join(text)+"\n")
    print("Saved report.txt, deltas.csv and comparison.png")


if __name__ == "__main__":
    main()
