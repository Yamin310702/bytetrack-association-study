"""Summarize the priority ablation with reference-relative differences."""
from collections import Counter
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    rows = list(csv.DictReader((ROOT/"combined_metrics.csv").open()))
    details = list(csv.DictReader((ROOT/"metrics.csv").open()))
    checks = json.loads((ROOT/"checks.json").read_text())
    assert len(rows)==8 and len(details)==52
    assert len(checks["reference_predictions_identical"])==22
    assert all(checks["reference_predictions_identical"].values())
    counts = Counter((r["benchmark"],r["variant"]) for r in csv.DictReader((ROOT/"priority_events.csv").open()))
    variants = ("recover_gap1","persistent3","high_priority3","full_priority3")
    labels = ("Recovery","3 hits\njoint matching","Confirmed first\nhigh boxes","Confirmed first\nhigh + recovery")
    fields = ("FP","FN","IDSW","Frag","IDF1","HOTA","low_visibility_matched")
    deltas = []
    lines = ["CONFIRMED-TRACK PRIORITY ABLATION", "",
        "Scope: 11 previously inspected development sequences; MOT17 5,316 frames and MOT20 8,931 frames.",
        "All variants share the same cached detector boxes. No detector rerun, GT-controlled tracking, parameter sweep or appearance model.",
        "The three-hit candidate rule, score floors, IoU gates, base R and buffer remain unchanged.",
        "recover_gap1: original recovery baseline.",
        "persistent3: previous joint first-stage matching; tentative low confirmation before lost-track low recovery.",
        "high_priority3: confirmed tracks reserve high-score boxes first; tentative tracks match remaining high boxes.",
        "full_priority3: high_priority3, plus confirmed lost-track recovery before tentative low confirmation.",
        "Three-hit confirmation applies to low-born candidates; original high-born confirmation is unchanged.", "",
        "Numerical evaluation: audited rectangular identity assignment. Legacy uncorrected IDF1 is not used.",
        "All 22 complete reference prediction arrays match previous outputs exactly. Their 26 audited metric rows are reused.", ""]
    fig, axes = plt.subplots(1,2,figsize=(14,5.3),layout="constrained")
    for ax,benchmark in zip(axes,("MOT17","MOT20")):
        local = {r["variant"]:r for r in rows if r["benchmark"]==benchmark}
        lines += [benchmark,"variant,"+",".join(fields)]
        for variant in variants:
            lines.append(variant+","+",".join(local[variant][k] for k in fields))
        for variant in ("high_priority3","full_priority3"):
            for ref in ("persistent3","recover_gap1"):
                delta={k:float(local[variant][k])-float(local[ref][k]) for k in fields}
                deltas.append(dict(benchmark=benchmark,variant=variant,reference=ref,**delta))
                lines.append(variant+" minus "+ref+": "+", ".join(f"{k}={v:+.4f}" if k in ("IDF1","HOTA") else f"{k}={v:+.0f}" for k,v in delta.items()))
        lines.append("Local high-stage conflict opportunities:")
        for variant in variants[1:]:
            lines.append(f"  {variant}: {counts[benchmark,variant]}")
        lines.append("These counts are local joint-vs-confirmed-first assignments on each method's own trajectory. They are not numbers of ID switches, and are not directly matched causal events across methods.")
        lines.append("Scene-level full_priority3 minus persistent3:")
        for scene in sorted({r["sequence"] for r in details if r["benchmark"]==benchmark and r["sequence"]!="COMBINED_SEQ"}):
            byvariant={r["variant"]:r for r in details if r["benchmark"]==benchmark and r["sequence"]==scene}
            lines.append(scene+": "+", ".join(f"{k}={float(byvariant['full_priority3'][k])-float(byvariant['persistent3'][k]):+.4f}" for k in ("IDF1","HOTA","IDSW","FP","FN","Frag")))
        lines.append("")
        x=np.arange(4)
        for offset,key,color in ((-.18,"IDF1","#16887e"),(.18,"HOTA","#294c70")):
            values=[float(local[v][key]) for v in variants]
            bars=ax.bar(x+offset,values,.33,color=color,label=key)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=labels,title=benchmark,ylabel="Score (higher is better)",
               ylim=(0,max(float(r[k]) for r in local.values() for k in ("IDF1","HOTA"))*1.18))
        ax.spines[["top","right"]].set_visible(False);ax.legend()
    fig.suptitle("Confirmed-track priority | development ablation",fontsize=16,weight="bold")
    fig.savefig(ROOT/"comparison.png",dpi=160);plt.close(fig)
    with (ROOT/"deltas.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(deltas[0]));writer.writeheader();writer.writerows(deltas)
    lines += ["Mechanism controls:",
        "High-score toy: one established confirmed track and a closer tentative low-born candidate both qualify. Joint matching consumes the box with the tentative candidate; confirmed-first returns it to the confirmed track.",
        "Low-score toy: a lost confirmed track and a tentative candidate both qualify. Recovery-first preserves the established track in that constructed case.",
        "All methods still require three consecutive observations for a fresh low-born candidate.", "",
        "Interpretation limits:",
        "This ablation tests the priority policy. It does not identify every incorrect identity decision or prove that an established track is always correct.",
        "Compare against both persistent3 and recover_gap1. A repair relative to persistent3 is not automatically an improvement over the original baseline.",
        "FP/FN/IDSW/Frag remain necessary even when aggregate IDF1/HOTA rise.",
        "No unseen-data generalization or statistical significance is established; both datasets have informed development.", "",
        "Reproduce from custom_opencv_tracker:",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../confirmed_priority_study/run.py --step check",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../confirmed_priority_study/run.py",
        "open ../confirmed_priority_study/results/combined_metrics.csv"]
    (ROOT/"report.txt").write_text("\n".join(lines)+"\n")
    print("Saved report.txt, deltas.csv and comparison.png")


if __name__=="__main__":
    main()
