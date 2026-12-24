"""Figures and transparent interpretation of the fixed HSV appearance trial."""
from collections import Counter
import csv
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE/"results"
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(name):return list(csv.DictReader((ROOT/name).open()))


def main():
    combined=read("combined_metrics.csv");details=read("metrics.csv")
    checks=json.loads((ROOT/"checks.json").read_text())
    assert len(combined)==6 and len(details)==39
    assert len(checks["zero_weight_reference_predictions_identical"])==11
    assert all(checks["zero_weight_reference_predictions_identical"].values())
    previous=list(csv.DictReader((HERE.parent/"confirmed_priority_study/results/combined_metrics.csv").open()))
    probe=read("probe_summary.csv");pair_data=read("probe_pairs.csv")
    audit=read("matching_audit.csv")
    colors=("#294c70","#16877f")
    deltas=[]
    lines=["FULL_PRIORITY3 + HSV APPEARANCE", "",
        "Development trial on all 11 previously inspected MOT17/MOT20 scenes (14,247 frames). No unseen validation.",
        "All detection boxes, score thresholds, IoU gates, priority ordering, confirmation rules, Kalman R and buffer settings remain unchanged.",
        "One setting selected before evaluation: quality=.75*IoU+.25*Bhattacharyya coefficient, within existing eligible pairs. Assignment still maximizes cardinality first.",
        "HSV 8x4x4 histogram from central 60% width, 15%-85% height. Descriptor is L1-normalized, including value to distinguish dark/light colors.",
        "Invalid clipped crops use IoU only. No new appearance rejection threshold or parameter search.",
        "Templates initialize on birth. Only high-score updates change templates (EMA .90/.10); low-score measurements never overwrite templates.",
        "This is a color appearance baseline, not a trained deep ReID model or a novelty claim.",
        "Audited identity evaluator is used; the previous large-array binary-add bug is avoided.",
        "Zero-weight control exactly reproduces every full_priority3 prediction file; its metric rows are reused after verification.", ""]
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7),layout="constrained")
    fields=("FP","FN","IDSW","Frag","IDF1","HOTA","low_visibility_matched")
    for ax,benchmark in zip(axes,("MOT17","MOT20")):
        local={r["variant"]:r for r in combined if r["benchmark"]==benchmark}
        base,appearance=local["full_priority3"],local["appearance025"]
        recovery=next(r for r in previous if r["benchmark"]==benchmark and r["variant"]=="recover_gap1")
        lines += [benchmark,"variant,"+",".join(fields)]
        for variant in ("full_priority3","appearance0_control","appearance025"):
            lines.append(variant+","+",".join(local[variant][k] for k in fields))
        delta={k:float(appearance[k])-float(base[k]) for k in fields}
        deltas.append(dict(benchmark=benchmark,**delta))
        lines.append("Appearance minus full_priority3: "+", ".join(f"{k}={v:+.5f}" if k in ("IDF1","HOTA") else f"{k}={v:+.0f}" for k,v in delta.items()))
        lines.append("Original recovery reference: "+", ".join(f"{k}={recovery[k]}" for k in fields))
        counts=Counter()
        for r in audit:
            if r["benchmark"]==benchmark:counts.update({k:int(v) for k,v in r.items() if k not in ("benchmark","sequence")})
        fraction=100*counts["weighted_pairs_not_in_iou_assignment"]/max(1,counts["weighted_matches"])
        lines.append("Assignment audit on the appearance trajectory: "+str(dict(counts)))
        lines.append(f"Weighted pairs not selected by local IoU-only assignment: {fraction:.4f}% of weighted matches. This is not identity accuracy or a cross-trajectory causal attribution.")
        lines.append("Per-sequence appearance differences:")
        for scene in sorted({r["sequence"] for r in details if r["benchmark"]==benchmark and r["sequence"]!="COMBINED_SEQ"}):
            byvariant={r["variant"]:r for r in details if r["benchmark"]==benchmark and r["sequence"]==scene}
            lines.append(scene+": "+", ".join(f"{k}={float(byvariant['appearance025'][k])-float(byvariant['full_priority3'][k]):+.5f}" for k in ("IDF1","HOTA","IDSW","FP","FN","Frag")))
        lines.append("")
        x=np.arange(3)
        for offset,key,color in ((-.18,"IDF1",colors[1]),(.18,"HOTA",colors[0])):
            values=[float(r[key]) for r in (recovery,base,appearance)]
            bars=ax.bar(x+offset,values,.33,color=color,label=key)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=["Original\nrecovery","Full priority\n3 hits","+ HSV\nappearance"],title=benchmark,
               ylabel="Score (higher is better)",ylim=(0,max(float(r[k]) for r in (recovery,base,appearance) for k in ("IDF1","HOTA"))*1.18))
        ax.spines[["top","right"]].set_visible(False);ax.legend()
    fig.suptitle("HSV appearance ranking | fixed-setting development trial",fontsize=15,weight="bold")
    fig.savefig(ROOT/"comparison.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.3),layout="constrained")
    for ax,benchmark in zip(axes,("MOT17","MOT20")):
        local=[r for r in pair_data if r["benchmark"]==benchmark]
        for field,label,color in (("same_identity_similarity","Same GT identity",colors[1]),("nearest_other_similarity","Nearest other GT identity","#d4a855")):
            ax.hist([float(r[field]) for r in local],bins=np.linspace(0,1,31),density=True,alpha=.6,color=color,label=label)
        ax.set(title=f"{benchmark} | {len(local)} pairs",xlabel="HSV Bhattacharyya coefficient",ylabel="Density",xlim=(0,1))
        ax.legend(fontsize=9);ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Offline GT-crop probe | adjacent frames, easier than real tracking",fontsize=13)
    fig.savefig(ROOT/"descriptor_probe.png",dpi=160);plt.close(fig)
    with (ROOT/"deltas.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(deltas[0]));writer.writeheader();writer.writerows(deltas)
    lines += ["Descriptor signal check:",
        "Fixed 10%,50%,90% frames and next frame for each sequence, 33 frame pairs total. Offline GT only.",
        "Compare same-person crop similarity with the nearest different person's current crop by image-plane center distance.",
        "Same-greater percentage is a paired ordering statistic, not tracking/ReID accuracy. Clean adjacent GT crops are easier than stale or misaligned tracker templates."]
    lines += [str(r) for r in probe]
    lines += ["", "Interpretation limits:",
        "Color cannot recover a missing detector box or reopen a pair excluded by the original motion/IoU gate.",
        "At maximum cardinality, color only changes the ranking among eligible assignments. A unique eligible pairing cannot be changed by this appearance setting.",
        "Color can be shared by different people, mixed with occluders/background, altered by illumination or become stale after motion/pose changes.",
        "No statistical significance or unseen-data generalization is established. Report all FP/FN/IDSW/Frag tradeoffs alongside IDF1/HOTA.",
        "Do not infer that a good adjacent GT-crop probe guarantees a useful long-gap association model.", "",
        "Verification: frozen original sources unchanged; all eleven zero-weight reference arrays exact; 39 metric rows; matching instrumentation reproduces all eleven weighted prediction files.",
        "Source JPEG filename/size/mtime metadata also matches the original detection inventories.", "",
        "Re-run from custom_opencv_tracker:",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../appearance_study/run_study.py --step check",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../appearance_study/run_study.py",
        "open ../appearance_study/results/combined_metrics.csv"]
    (ROOT/"report.txt").write_text("\n".join(lines)+"\n")
    print("Saved report.txt, deltas.csv, comparison.png and descriptor_probe.png")


if __name__=="__main__":main()
