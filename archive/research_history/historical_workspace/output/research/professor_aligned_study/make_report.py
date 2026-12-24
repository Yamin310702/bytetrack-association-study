"""Professor-feedback map, core-algorithm report and controlled result figures."""
from collections import Counter,defaultdict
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
    rows=read("combined_metrics.csv");details=read("metrics.csv")
    assert len(rows)==12 and len(details)==78
    checks=json.loads((ROOT/"checks.json").read_text())
    assert len(checks["baseline_original_tracker_replays"])==33
    outcomes=defaultdict(Counter)
    for r in read("baseline_outcome_summary.csv"):
        outcomes[r["benchmark"],r["outcome"]].update({k:int(v) for k,v in r.items() if k not in ("benchmark","sequence","outcome")})
    gates=defaultdict(Counter)
    for r in read("gate_counters.csv"):
        gates[r["benchmark"],r["variant"]].update({k:int(v) for k,v in r.items() if k not in ("benchmark","sequence","variant")})
    variants=("iou010","iou015","iou_adaptive","euclidean010","mahalanobis010","mahalanobis_adaptive")
    labels=("IoU\n0.10","IoU\n0.15","IoU\nadaptive","Euclidean\n0.10","Mahalanobis\n0.10","Mahalanobis\nadaptive")
    fields=("FP","FN","IDSW","Frag","IDF1","HOTA","low_visibility_matched")
    deltas=[]
    lines=["PROFESSOR-ALIGNED BYTE-STYLE TRACKER STUDY", "",
        "Main scope: independently assembled OpenCV/YOLOX-S/Kalman/IoU tracker; low-score false positives; prediction uncertainty; state-dependent confidence threshold.",
        "MOT17 is the primary experiment; MOT20 is supplemental. All 11 scenes and 14,247 frames have been inspected previously: development data, not independent validation.",
        "Appearance, low-score births, extra low-score gap recovery and measurement-noise scaling are excluded from every method in this study.",
        "The user-project tracker and new experiment code are AI-assisted. This is a custom ByteTrack-style implementation, not a numerical reproduction of the official ByteTrack tracker or published results.", "",
        "Feedback-to-evidence map:",
        "1. Implement and inspect the core algorithm: custom_opencv_tracker/tracker.py; new isolated tracker_variant.py. OpenCV KalmanFilter and SciPy Hungarian matching are used; YOLOX-S is pretrained, not trained here.",
        "2. Low-confidence detection benefit/FP tradeoff: fixed .10 vs .15 and adaptive confidence, combined_metrics.csv and baseline_low_outcomes.csv.",
        "3. Why extra motion distance can hurt: Euclidean vs Mahalanobis under identical low-score IoU .50 matching, rejected_edges.csv, outcome diagnostics and case_figures/.",
        "4. Does the motion gate account for Kalman uncertainty? Mahalanobis explicitly uses predicted covariance errorCovPre, not corrected errorCovPost.",
        "5. Adaptive thresholds: compare iou_adaptive to the two fixed floors, and mahalanobis_adaptive to mahalanobis010.", "",
        "Core algorithm in execution order:",
        "Read each original JPEG with OpenCV -> use that frame's cached YOLOX-S boxes -> predict retained tracks -> associate high-score boxes -> associate remaining active confirmed tracks with low-score boxes -> initialize tentative tracks from unmatched high-score boxes -> export matched detections with IDs.",
        "Detection is available every frame; Kalman prediction also runs every frame. This experiment does not skip YOLO frames. Caches avoid repeating identical detector inference.",
        "State is [cx,cy,w,h,vx,vy,vw,vh]. Existing Q/R scale with box height. High threshold .60, high IoU .30, low IoU .50. High-born tentative tracks require a next-frame high match.",
        "Confirmed tracks remain retained for a source-FPS one-second buffer, but low-score matching only considers tracks seen in the immediately previous frame. Lost tracks can reconnect through high-score association.", "",
        "Methods (second-stage center-position hard gating only):",
        "iou010 / iou015: fixed lower score floors .10/.15; no extra motion gate.",
        "iou_adaptive: floor .10 when last high-score match was <=2 frames ago, otherwise .15. This existing state heuristic is deliberately simple; it is not a new learned threshold model.",
        "euclidean010: r=[detected cx,cy]-predicted center; dE²=(rx²+ry²)/sigma_R². R is isotropic center measurement noise. This is measurement-scale-normalized Euclidean, not a constant pixel radius.",
        "mahalanobis010: dM²=r^T S^-1 r, S=H_position P_pre H_position^T + R_position.",
        "mahalanobis_adaptive: the same Mahalanobis gate plus the existing adaptive score floor.",
        "Gate cutoff chi2(.95,2)=5.991464547. This nominal cutoff is conventional, not evidence that this heuristic Kalman model has calibrated 95% coverage.",
        "No weighted motion/IoU cost fusion, appearance or tuning sweep is tested. Conclusions apply to this hard-gate configuration.", ""]
    fig,axes=plt.subplots(1,2,figsize=(16,5.6),layout="constrained")
    for ax,benchmark in zip(axes,("MOT17","MOT20")):
        local={r["variant"]:r for r in rows if r["benchmark"]==benchmark}
        lines += [benchmark,"variant,"+",".join(fields)]
        for v in variants:
            lines.append(v+","+",".join(local[v][k] for k in fields))
            if v!="iou010":
                delta={k:float(local[v][k])-float(local['iou010'][k]) for k in fields}
                deltas.append(dict(benchmark=benchmark,variant=v,reference="iou010",**delta))
                lines.append("  minus IoU .10: "+", ".join(f"{k}={value:+.5f}" if k in ("IDF1","HOTA") else f"{k}={value:+.0f}" for k,value in delta.items()))
        c=outcomes[benchmark,"same_gt_as_previous_frame"];f=outcomes[benchmark,"clear_false_positive"]
        lines += ["",
            f"On unchanged baseline-selected low outputs: Euclidean would reject {c['euclidean_rejects']} of {c['outputs']} same-GT continuation observations and {f['euclidean_rejects']} of {f['outputs']} CLEAR false positives.",
            f"Mahalanobis would reject {c['mahalanobis_rejects']} same-GT continuation observations and {f['mahalanobis_rejects']} CLEAR false positives.",
            f"Mahalanobis passes {c['mahalanobis_passes_euclidean_rejects']} useful same-GT baseline observations that Euclidean would reject.",
            f"Adaptive .15 floor would remove {c['adaptive_floor_rejects']} same-GT baseline observations and {f['adaptive_floor_rejects']} false positives when the last high match is old.",
            "These are one-step baseline counterfactual masks, not counts of globally corrected errors.",
            "Actual gate-run edge counts: "+str({v:gates[benchmark,v]["gate_rejected_edges"] for v in variants}),""]
        x=np.arange(len(variants))
        for offset,key,color in ((-.18,"IDF1","#17877d"),(.18,"HOTA","#294c70")):
            values=[float(local[v][key]) for v in variants]
            bars=ax.bar(x+offset,values,.33,color=color,label=key)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
        ax.set(xticks=x,xticklabels=labels,title=benchmark,ylabel="Score (higher is better)",
            ylim=(0,max(float(r[k]) for r in local.values() for k in ("IDF1","HOTA"))*1.2))
        ax.tick_params(axis="x",labelsize=9);ax.spines[["top","right"]].set_visible(False);ax.legend()
    fig.suptitle("Professor-aligned core tracker | motion uncertainty and confidence floors",fontsize=16,weight="bold")
    fig.savefig(ROOT/"core_results.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    for ax,benchmark in zip(axes,("MOT17","MOT20")):
        x=np.arange(2)
        for offset,key,color,label in ((-.18,"euclidean_rejects","#c2764e","Euclidean"),(.18,"mahalanobis_rejects","#198b83","Mahalanobis")):
            values=[100*outcomes[benchmark,outcome][key]/outcomes[benchmark,outcome]["outputs"] for outcome in ("same_gt_as_previous_frame","clear_false_positive")]
            bars=ax.bar(x+offset,values,.33,color=color,label=label)
            ax.bar_label(bars,fmt="%.2f%%",padding=3,fontsize=9)
        ax.set(xticks=x,xticklabels=["Same-GT continuation","CLEAR false positive"],title=benchmark,ylabel="Baseline-selected low outputs rejected (%)")
        ax.spines[["top","right"]].set_visible(False);ax.legend()
    fig.suptitle("Why fewer false positives can still mean worse tracking",fontsize=14,weight="bold")
    fig.savefig(ROOT/"gate_rejection_tradeoff.png",dpi=160);plt.close(fig)
    with (ROOT/"deltas.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(deltas[0]));w.writeheader();w.writerows(deltas)
    isotropic=0;total=0;ratios=[]
    for r in csv.DictReader((ROOT/"baseline_selected_low.csv").open()):
        total+=1
        isotropic+=abs(float(r["covariance_xx"])-float(r["covariance_yy"]))<1e-9 and abs(float(r["covariance_xy"]))<1e-9
        ratios.append(np.sqrt(float(r["covariance_xx"]))/float(r["measurement_sigma"]))
    lines += ["What the experiments explain:",
        "1. Extra hard gates can reject correct low-score observations as well as false positives. At fixed .10, both Euclidean and Mahalanobis lowered combined IDF1/HOTA relative to the ungated .10 control in both datasets. Mahalanobis plus adaptive also lowered these scores relative to the ungated adaptive control.",
        "2. Mahalanobis protects many useful observations that R-only Euclidean rejects, but accepts most geometrically plausible false positives as well. It is not an identity classifier.",
        "3. A single rejected low observation can break subsequent low association because the original implementation requires an active track from the previous frame. See cascade_control.json: one Euclidean rejection produces three missing low outputs, then a high box reconnects the same ID.",
        "4. Edge rejections cannot be equated to global FP/FN changes; trajectories and eligibility change after an intervention.",
        "5. Confidence floors trade coverage against false positives. Fixed .15 improves combined MOT17 IDF1/HOTA but lowers them on MOT20. The current simple adaptive policy does not dominate both fixed settings.",
        f"6. This Kalman model's center S is isotropic in {isotropic}/{total} baseline low-output samples. In this model Mahalanobis adapts a circular radius, not an oriented ellipse. Its radius is {min(ratios):.3f}-{max(ratios):.3f} times the R-only radius in those selected samples.",
        "The covariance shape is a property of this model, not a general limitation of Mahalanobis distance.",
        "7. NIS summaries here are conditional on IoU/score and baseline matching. They do not constitute unbiased Kalman-noise calibration.", "",
        "Defensible research conclusion:",
        "Prediction uncertainty changes which low-score observations survive a motion gate. Ignoring P is more restrictive in this configuration. Neither a conventional Mahalanobis gate nor the tested state threshold guarantees better global tracking; useful-observation rejection and lifecycle cascades explain the observed tradeoffs.",
        "Report the controlled failure analysis rather than claim a new best tracker. Additional Q/R calibration or adaptive-policy design would require its own prespecified experiment and new validation data.", "",
        "How to present to the professor:",
        "A. Explain your detector/Kalman/IoU/low-score matching and active/lost/tentative states.",
        "B. Show the six-method matrix and shared detections; introduce FP/FN/IDSW/Frag and audited IDF1/HOTA.",
        "C. Show Euclidean versus Mahalanobis on identical core settings; use the original-frame circles/ellipses and labelled gate outcomes.",
        "D. Show the synthetic cascade as mechanism evidence, then actual whole-sequence changes. Do not claim every dataset FN is caused by that toy mechanism.",
        "E. Compare fixed/adaptive thresholds; show opposite effects across datasets and state the limitation.", "",
        "Reproduce from custom_opencv_tracker:",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../professor_aligned_study/run_study.py --step check",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../professor_aligned_study/run_study.py",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../professor_aligned_study/diagnose.py",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../professor_aligned_study/cascade_control.py",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../professor_aligned_study/render_cases.py",
        "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 ../professor_aligned_study/make_report.py", "",
        "Primary references:",
        "OpenCV predicted covariance/state and measurement covariance: https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html",
        "Conventional position-only chi-square gate: https://raw.githubusercontent.com/nwojke/deep_sort/master/deep_sort/kalman_filter.py",
        "Earlier official ByteTrack gating replay is a separate experiment using a different implementation/cache; do not mix its metrics with this custom tracker study.", "",
        "Validation: 33 original-tracker replay controls, all 78 metric rows and aggregate sums checked; original frozen project sources unchanged. No unseen-data generalization or significance claim."]
    (ROOT/"report.txt").write_text("\n".join(lines)+"\n")
    guide='''Professor feedback အတိုင်း အဓိက research ကို ဒီ folder မှာ စီထားပါတယ်။

၁။ ဘာကို လုပ်ထားသလဲ
ကိုယ်ပိုင် OpenCV + YOLOX + Kalman + IoU tracker ရဲ့ low-confidence matching ကို စစ်ထားပါတယ်။
Appearance၊ low-score track အသစ်ဖွင့်ခြင်း၊ extra gap recovery တို့ကို ဒီစမ်းသပ်မှုမှာ မထည့်ပါ။
MOT17 ကို primary experiment၊ MOT20 ကို supplemental experiment အဖြစ် သုံးထားပါတယ်။
နှစ်ခုလုံးကို အရင်က စစ်ထားပြီးဖြစ်လို့ development data အဖြစ်သာ ရှင်းပြပါ။

၂။ Professor ကို ရှင်းပြရမယ့် အစဉ်
အရင် ကိုယ့် tracker ဘယ်လိုအလုပ်လုပ်သလဲကို ပြပါ။
ပြီးမှ fixed threshold 0.10 / 0.15 / state-based adaptive ကို နှိုင်းယှဉ်ပါ။
နောက် IoU တူတူပေါ်မှာ Euclidean gate နဲ့ Mahalanobis gate ကို နှိုင်းယှဉ်ပါ။
နောက်ဆုံး GT နဲ့စစ်ထားတဲ့ useful observations / FP rejection နဲ့ frame examples ကို ပြပါ။

၃။ အဓိကတွေ့ချက်
Euclidean control က prediction covariance P ကို မထည့်ပါ။
Mahalanobis က P + R ကို သုံးလို့ uncertainty များရင် observation ကို ပိုခွင့်ပြုပါတယ်။
ဒါပေမယ့် Mahalanobis ထည့်လိုက်ရုံနဲ့ လူမှန်ကို အမြဲခွဲမရပါ။
တူညီသော confidence policy နဲ့နှိုင်းယှဉ်ရာမှာ စမ်းထားတဲ့ motion gates တွေက FP လျော့ပေမယ့် useful observations ပါ ပယ်မိလို့ combined IDF1/HOTA တိုးမလာပါ။

၄။ တစ်ကြိမ်လွတ်ရုံနဲ့ နောက် frames တွေပါ ဘာကြောင့်လွတ်သလဲ
လက်ရှိ core tracker က low-score matching ကို အရင် frame မှာတွေ့ထားတဲ့ active track အတွက်ပဲ လုပ်ပါတယ်။
Gate က low-score box တစ်ခုကို ပယ်လိုက်ရင် နောက် frame မှာ track က low-score stage အတွက် eligible မဖြစ်တော့ပါ။
ဒီအတွက် one gate rejection က future FN အများကြီးဖြစ်စေနိုင်ပါတယ်။
cascade_control.json က synthetic example နဲ့ ဒီ mechanism ကို အတည်ပြုထားတာပါ။
Dataset ပေါ်က FN အားလုံးကို ဒီ mechanism တစ်ခုတည်းကြောင့်လို့ မပြောပါ။

၅။ Threshold ကောက်ချက်
Threshold မြှင့်တာက FP လျော့ပေမယ့် လူလွတ်မှု FN တိုးနိုင်ပါတယ်။
MOT17 မှာ fixed 0.15 က IDF1/HOTA နည်းနည်းပိုကောင်းသော်လည်း MOT20 မှာ fixed 0.10 က ပိုကောင်းပါတယ်။
လက်ရှိ adaptive policy က dataset နှစ်ခုလုံးမှာ fixed settings အားလုံးထက် မကောင်းနိုင်သေးပါ။

၆။ အဓိကဖိုင်များ
results/report.txt — အသေးစိတ် methodology / result / limitations
results/combined_metrics.csv — dataset နှစ်ခုလုံး၊ နည်းလမ်း ၆ ခုစီ
results/metrics.csv — scene တစ်ခုချင်းရလဒ်
results/core_results.png — presentation မှာပြနိုင်တဲ့ result figure
results/gate_rejection_tradeoff.png — useful observations နဲ့ FP တို့ကို gate က ပယ်တဲ့နှုန်း
results/case_figures/ — original frame ပေါ်က gating evidence
tracker_variant.py — ကိုယ်ပိုင် tracker ပေါ်က motion-gate implementation

Professor ကို ပြောပြနိုင်တဲ့ Korean summary:
교수님 피드백에 따라 OpenCV, YOLO 검출, Kalman Filter와 IoU 기반 추적을 직접 구성했습니다.
저신뢰도 매칭 단계에서 Euclidean과 Mahalanobis 게이트를 비교하고, 고정 임계값과 추적 상태 기반 가변 임계값을 분리해서 실험했습니다.
Mahalanobis는 예측 불확실성을 반영하지만, 추가 게이트가 유효한 관측도 제거하여 전체 추적 성능 향상을 보장하지 않았습니다.
특히 한 번의 관측 거절이 이후 저신뢰도 매칭을 끊을 수 있는 생명주기 효과를 확인했습니다.

Implementation ရှင်းပြရာမှာ AI-assisted code၊ OpenCV/SciPy libraries နဲ့ pretrained YOLOX ကို သုံးထားကြောင်း တိတိကျကျ ဖော်ပြပါ။
'''
    (HERE/"START_HERE_MM.txt").write_text(guide)
    print("Saved report, Burmese guide, delta table and two figures.")


if __name__=="__main__":main()
