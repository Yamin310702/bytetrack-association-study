"""Generate figures and a reproducible report from completed diagnostic tables."""
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(name):
    return list(csv.DictReader((HERE / name).open()))


def main():
    rows = read("summary.csv")
    total = next(r for r in rows if r["sequence"] == "COMBINED_SEQ")
    scenes = [r for r in rows if r["sequence"] != "COMBINED_SEQ"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#183047", "axes.labelcolor": "#183047"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    x = np.arange(4)
    for delta, field, label, color in ((-.24, "raw_candidate", "At least one cached box", "#c5d5de"),
                                      (0, "detector_matched", "Detector one-to-one match", "#188681"),
                                      (.24, "tracker_matched", "Recovery tracker CLEAR match", "#223f62")):
        values = [100*int(r[field])/int(r["gt"]) for r in scenes]
        bars = axes[0].bar(x+delta, values, .23, label=label, color=color)
        axes[0].bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
    axes[0].set(xticks=x, xticklabels=["01", "02", "03", "05"], ylim=(0, 76),
                xlabel="MOT20 sequence", ylabel="Eligible GT instances matched (%)",
                title="Coverage drops at both detector and tracker")
    axes[0].legend(loc="upper right", fontsize=9)
    bottom = np.zeros(4)
    for field, label, color in (("no_cached_detection_iou050", "No cached detection at IoU >= 0.50", "#be5167"),
                                ("low_detection_no_confirmed_prediction_iou050", "Low-score box; no overlapping confirmed prediction", "#e6b45c"),
                                (None, "Other missed-instance categories", "#738b9c")):
        if field is None:
            values = 100-bottom
        else:
            values = np.array([100*int(r.get(field, 0))/int(r["fn"]) for r in scenes])
        axes[1].bar(x, values, .65, bottom=bottom, color=color, label=label)
        for xx, vv, bb in zip(x, values, bottom):
            if vv > 9:
                axes[1].text(xx, bb+vv/2, f"{vv:.1f}%", ha="center", va="center", color="white", weight="bold")
        bottom += values
    axes[1].set(xticks=x, xticklabels=["01", "02", "03", "05"], ylim=(0, 128),
                yticks=[0, 25, 50, 75, 100], xlabel="MOT20 sequence", ylabel="Share of recovery-baseline FN (%)",
                title="Two observed bottlenecks explain most misses")
    axes[1].legend(loc="upper center", fontsize=8.5)
    fig.suptitle("MOT20 diagnosis | frozen YOLOX-S + custom tracker", fontsize=17, weight="bold")
    fig.savefig(HERE / "diagnosis_overview.png", dpi=160)
    plt.close(fig)

    bins = defaultdict(Counter)
    for r in read("stratified_recall.csv"):
        bins[r["attribute"], r["bin"]].update({k: int(r[k]) for k in ("gt", "detector_matched", "tracker_matched")})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, attribute, labels, title in ((axes[0], "network_height_px", ["<16", "16-32", "32-64", ">=64"], "Apparent size after 640-pixel resize"),
                                        (axes[1], "visibility", ["<0.30", "0.30-0.70", ">=0.70"], "Ground-truth visibility")):
        xx = np.arange(len(labels))
        for delta, field, label, color in ((-.17, "detector_matched", "Detector one-to-one", "#188681"),
                                          (.17, "tracker_matched", "Recovery tracker", "#223f62")):
            values = [100*bins[attribute, b][field]/bins[attribute, b]["gt"] for b in labels]
            bars = ax.bar(xx+delta, values, .32, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
        ax.set(xticks=xx, xticklabels=labels, ylim=(0, 85), ylabel="Matched GT instances (%)", title=title)
        ax.legend(fontsize=9)
    fig.suptitle("Small and occluded people have lower coverage | association, not isolated causal effects", fontsize=12)
    fig.savefig(HERE / "size_visibility.png", dpi=160)
    plt.close(fig)

    fp = Counter()
    for r in read("fp_switch_summary.csv"):
        fp.update({k: int(v or 0) for k, v in r.items() if k != "sequence"})
    stage = Counter()
    for r in read("sampled_detector_stages.csv"):
        stage.update({k: int(r[k]) for k in ("gt", "post_candidate", "removed_by_nms", "person_score_below010", "class_argmax_filter", "no_person_argmax_box_iou050")})
    lines = ["MOT20 FAILURE ANALYSIS", "", "Scope and verification",
             "All four MOT20 training sequences, 8,931 frames. Frozen model, code and original results unchanged.",
             "Detailed FN/FP/IDSW diagnosis uses recover_gap1 as the reference, to isolate noise-rule changes separately.",
             "Cached detector/GT hashes verified. All four CLEAR metric sets and exact tracking replays reproduced.",
             "GT counts below refer to annotated person-frame instances, not unique people.", "",
             f"Eligible GT instances: {total['gt']}; recovery FN: {total['fn']}; FP: {total['fp']}.",
             f"Detector maximum-cardinality one-to-one recall at IoU>=.50: {100*int(total['detector_matched'])/int(total['gt']):.3f}%.",
             f"Recovery tracker CLEAR recall: {100*int(total['tracker_matched'])/int(total['gt']):.3f}%.",
             "Detector recall is a framewise geometric diagnostic, not an oracle identity-tracking score.", "",
             "Exact descriptive partition of baseline FN:"]
    excluded = {"sequence", "gt", "fn", "fp", "raw_candidate", "detector_matched", "tracker_matched", "high_candidate"}
    for key in sorted(set(total)-excluded, key=lambda k: -int(total[k] or 0)):
        value = int(total[key] or 0)
        lines.append(f"{key}: {value:,} ({100*value/int(total['fn']):.3f}% of FN)")
    lines += ["", "Interpretation of the leading tracker category:",
              "A detector-assigned low-score box exists, but no current confirmed Kalman prediction overlaps it at IoU>=.50.",
              "This can reflect absent confirmation/initialization, expired tracks or inaccurate predictions; it does not prove which mechanism dominates.",
              "The code births tracks at score>=.60 and normally confirms with another high-score observation.",
              f"Only {100*int(total['high_candidate'])/int(total['gt']):.3f}% of all GT instances have any cached high-score IoU>=.50 candidate.",
              "MOT20-05 has only 2.408% high-score candidate coverage. This is consistent with scarce track-initialization opportunities; a threshold intervention is needed to quantify causality.",
              "", "Size and visibility stratification (pooled across sequences):"]
    for (attribute, value), c in bins.items():
        lines.append(f"{attribute}={value}, GT={c['gt']:,}: detector recall {100*c['detector_matched']/c['gt']:.3f}%, tracker recall {100*c['tracker_matched']/c['gt']:.3f}%")
    lines += ["These are associations; size, crowding, visibility and sequence are confounded.", "", "False-positive and identity-switch observations:"]
    lines += [f"{key}: {value:,}" for key, value in fp.items()]
    lines += ["Partial-overlap FP can reflect poor localization or wrong/merged person boxes; overlap alone cannot distinguish them.",
              "No-overlap FP can include unlabelled objects; it is not proof of a background hallucination.",
              "A switch after a GT-match gap does not prove physical occlusion or that the recovery stage itself caused the switch.",
              "", "Raw detector-stage probe (12 fixed frames: 10%, 50%, 90% of each sequence):"]
    lines += [f"{key}: {value:,}" for key, value in stage.items()]
    lines += ["The original adapter reproduced every sampled cache array within numerical tolerance.",
              "No RGB/resize/grid decoding inconsistency was identified against the inspected OpenCV Zoo reference conventions.",
              "https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_yolox/demo.py",
              "https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_yolox/yolox.py",
              "Sample stage counts use candidate existence, not one-to-one recall. Very weak raw boxes can overlap GT by chance.",
              "Sample-stage proportions must not be extrapolated to all 8,931 frames.", "",
              "Research implications:",
              "1. Broad underperformance cannot be explained by Kalman measurement-noise choice alone.",
              "2. Prioritize detector score/coverage and confirmed-track support, then identity association after gaps.",
              "3. Keep the completed frozen four-method results. New threshold/NMS/resolution interventions are new development experiments.",
              "4. Change one component at a time; share detections when comparing tracker rules and report FP/FN/IDSW/Frag together.",
              "5. Lowering scores, loosening gates or increasing lost-track age may also increase false positives and identity errors.",
              "6. Appearance association is a possible future intervention, not demonstrated by these diagnostics.", "",
              "Reproduce from the computer vision lecture workspace:",
              "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/mot20_failure_analysis/run.py",
              "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/mot20_failure_analysis/probe_detector.py",
              "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/mot20_failure_analysis/audit_fp_switches.py",
              "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/mot20_failure_analysis/make_report.py"]
    (HERE / "report.txt").write_text("\n".join(lines)+"\n")
    print("Saved report.txt, diagnosis_overview.png and size_visibility.png")


if __name__ == "__main__":
    main()
