"""Render the confirmed-track support diagnostic and its limitations."""
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "support_study"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    rows = list(csv.DictReader((OUT / "summary.csv").open()))
    c = next(r for r in rows if r["sequence"] == "COMBINED_SEQ")
    value = lambda key: int(c.get(key) or 0)
    n = value("target_count")
    groups = [
        ("No earlier CLEAR match to a confirmed track", value("no_prior_clear_link_no_high_candidate_history")+value("no_prior_clear_link_despite_high_candidate_history")),
        ("Previously linked tracks no longer retained", value("previously_linked_tracks_no_longer_retained")),
        ("Previous track links reassigned to other GT", value("all_previous_track_links_reassigned_to_other_gt")),
        ("Linked tracks retained, but outside low-score gap", value("retained_linked_tracks_outside_low_recovery_gap")),
        ("Recent linked track; prediction misses IoU gate", value("retained_recent_linked_prediction_misses_iou_gate")),
    ]
    assert sum(v for _, v in groups) == n == 320155
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(12, 5.1))
    percentages = [100*v/n for _, v in groups]
    bars = ax.barh(range(len(groups)), percentages, color=["#1c817d", "#274a6a", "#7892a5", "#d4ac5e", "#ba566f"], height=.65)
    ax.set_yticks(range(len(groups)), [name for name, _ in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 74)
    ax.set_xlabel("Share of the 320,155 targeted low-score misses (%)")
    for bar, (_, count), pct in zip(bars, groups, percentages):
        ax.text(pct+.6, bar.get_y()+bar.get_height()/2, f"{count:,}  ({pct:.2f}%)", va="center", fontsize=10)
    ax.set_title("Track history dominates this diagnostic subset", loc="left", fontsize=17, weight="bold", pad=18)
    fig.text(.02, .025, "Past CLEAR links approximate GT-to-track history. These categories are descriptive; no tracking parameters were changed.", fontsize=9, color="#4b6172")
    fig.subplots_adjust(left=.405, right=.98, top=.84, bottom=.17)
    fig.savefig(OUT / "support_breakdown.png", dpi=160)
    plt.close(fig)

    details = json.loads((OUT / "additional_stats.json").read_text())
    lines = ["TRACK SUPPORT DIAGNOSTIC: MOT20", "",
             "Question: Within the 320,155 low-score detection misses lacking an overlapping confirmed prediction, what track history is available?",
             "Dataset: all 8,931 frames of MOT20-01/02/03/05. Baseline: recover_gap1.",
             "Original tracker/model/cache files and parameters remain unchanged.",
             "All four complete prediction arrays exactly reproduce the existing baseline outputs.",
             "Per-scene target counts exactly reproduce the previous FN audit.",
             "Offline GT analysis only: no GT influences tracking or current-frame association.", "",
             "Combined descriptive categories (denominator = 320,155, not all FN):"]
    for name, count in groups:
        lines.append(f"{name}: {count:,} ({100*count/n:.3f}%)")
    lines += ["", "No-prior-link subgroup:",
              f"No earlier high-score (>=.60, GT IoU>=.50) candidate: {value('no_prior_clear_link_no_high_candidate_history'):,}.",
              f"At least one earlier high-score candidate: {value('no_prior_clear_link_despite_high_candidate_history'):,}.",
              "Only 7,770 of the latter subgroup have any earlier pair of consecutive high-score candidate frames.",
              "A geometric candidate pair is an initialization opportunity, not proof that Hungarian association selected that pair or that an identity was correct.", "",
              "Geometric last-box probe:",
              f"Within {value('retained_recent_linked_prediction_misses_iou_gate'):,} recent linked prediction misses, {value('recent_prediction_miss_last_box_would_pass'):,} would pass IoU>=.50 using the last observed box instead of the predicted box.",
              "This is a hypothetical geometric comparison only, not an evaluated tracker variant or a demonstrated improvement.",
              "Old GT links may be wrong or stale. Prediction failures may include wrong-person association, box changes, or motion mismatch.", "",
              "Synthetic mechanism controls (six assertions passed):",
              "1. Twelve identical score=.20 detections from a fresh tracker: no exported outputs.",
              "2. Same box with score=.90 for the first two frames, then .20 for ten: 11 exported outputs (the first birth frame is tentative).",
              "3. One missed frame followed by the low-score box: recovery succeeds.",
              "4. Two missed frames followed by the low-score box: no output, although the confirmed track remains retained.",
              "5. After the buffer expires, the confirmed track is removed.",
              "6. Deliberately injecting wrong velocity in the toy track makes the otherwise identical low-score box fail the predicted-box gate.",
              "These toy interventions establish code mechanisms; they are not MOT20 gains.", "",
              "Limitations:",
              "A GT-linked track means one linked by earlier successful CLEAR matches, using only past frames.",
              "No prior CLEAR link does not prove no confirmed track ever existed for that physical person.",
              "Historical GT ownership is the last earlier CLEAR match of each track; identity switches and unmatched false-positive updates can make that ownership stale.",
              "No longer retained refers to previously linked IDs; it does not rule out unlinked replacement tracks for the same person.",
              "The target is a conditional subset of misses, not a decomposition of all detector/identity errors.",
              "MOT20 has now been inspected for diagnostics. Any method designed using these cases needs new independent validation.", "",
              "Research implication:",
              "Within this subset, lack of previous correct output links and loss of retained links are much more common than a recent linked prediction alone failing its spatial gate.",
              "Prioritize a controlled initialization/reinitialization study. Existing low-score birth_040 previously increased ID switches on MOT17; do not treat simple threshold lowering as an established solution.",
              "A future trial should test persistent low-score evidence with confirmation, against the unchanged recovery baseline, and report FP/FN/IDSW/Frag/IDF1/HOTA together.",
              "No method improvement has been demonstrated in this diagnostic run.", "",
              "Files: events.csv (320,155 event rows), categories.csv, summary.csv, checks.json, mechanism_controls.json, additional_stats.json, example_cases.json.", "",
              "Reproduce from custom_opencv_tracker directory:",
              "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../mot20_failure_analysis/support_study.py",
              "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../mot20_failure_analysis/mechanism_controls.py"]
    (OUT / "report.txt").write_text("\n".join(lines)+"\n")
    print("Saved support_study/report.txt and support_breakdown.png")


if __name__ == "__main__":
    main()
