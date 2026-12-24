from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'verified';s=json.loads((O/'summary.json').read_text());p=s['primary'];b=s['official'];mem=s['memory'];mp=next(r for r in mem if r['method']=='V138_s20261203');mb=next(r for r in mem if r['method']=='Official_ByteTrack')
report=f'''# Verified Colab Tesla T4 results

All 8 full runs completed: two repeats of official ByteTrack and three frozen V138 seeds on MOT17-04/05/11 (2,787 frames per run). Timing excludes the first 10 frames per scene, leaving 2,757 timing frames per run. No CPU control was run on Colab.

## Accuracy

| Method | FN | FP | IDSW | IDF1 | HOTA | Frag |
|---|---:|---:|---:|---:|---:|---:|
| Official ByteTrack | 28,557 | 2,579 | 127 | 59.164 | 46.999 | 299 |
| V138 seed 1 | 24,519 | 4,299 | 128 | 65.877 | 52.631 | 496 |
| V138 seed 2 | 24,519 | 4,299 | 131 | 65.493 | 52.408 | 496 |
| V138 seed 3, primary | 24,519 | 4,299 | 132 | 64.914 | 52.066 | 496 |

Native metrics independently recomputed locally match all 8 uploaded method/repeat metric tables. Metrics match the CPU reference. The frame/ID columns match in all 24 scene outputs; coordinate arrays are not byte-identical to CPU (maximum box-coordinate difference {s['max_CPU_box_coordinate_difference_px']:.6f} px). Both T4 repeats have identical prediction arrays. These are backend/reproduction checks, not new independent accuracy tests.

## Runtime and memory

Two-repeat mean latency, primary seed, Tesla T4 and one CPU thread:

| Measure | Official ByteTrack | V138 primary |
|---|---:|---:|
| Measured full pipeline, ms/frame | {b['pipeline_wall_ms']:.3f} | {p['pipeline_wall_ms']:.3f} |
| Throughput equivalent from mean latency, FPS | {b['FPS']:.2f} | {p['FPS']:.2f} |
| Tracking-only, ms/frame | {b['tracking_only_ms']:.3f} | {p['tracking_only_ms']:.3f} |
| CUDA peak allocated, MiB, max over repeats | {mb['CUDA_peak_allocated_MiB']:.2f} | {mp['CUDA_peak_allocated_MiB']:.2f} |
| CUDA peak reserved, MiB, max over repeats | {mb['CUDA_peak_reserved_MiB']:.2f} | {mp['CUDA_peak_reserved_MiB']:.2f} |
| CPU RSS maximum sample, MiB | {mb['RSS_max_sample_MiB']:.2f} | {mp['RSS_max_sample_MiB']:.2f} |

V138 requires {s['primary_pipeline_time_ratio']:.2f} times as much pipeline time as official ByteTrack in this setup. Its appearance extraction stage averages {p['OSNet_ms']:.3f} ms/frame ({s['primary_OSNet_share_pct']:.1f}% of full pipeline time). This stage includes CPU crop/preprocessing, device transfers, OSNet inference and normalization. It is not a CUDA-kernel-only profile. Official ByteTrack has no OSNet stage. Do not attribute all of the difference to OSNet alone; the own tracking/context/assignment stage is also more expensive.

Per-method pipelines are measured in separate processes with synchronized CUDA, image IO, transfers and fresh every-frame extraction included. Prediction export, GT metrics and external logs are excluded. FPS here is the reciprocal of mean measured frame latency, not sustained camera/video throughput including rendering/export. Neural modules use CUDA; original Kalman, Hungarian, context, lifecycle and IO remain CPU. Both processes load the common joint-model container; official also retains the small unused motion head.

GPU allocated/reserved peaks include model/tensor storage. CPU RSS is sampled, not a true process peak. These differ from the previous Mac's sampled retained-state measurement. Do not compare 278.66 MiB CUDA peak directly with 178.63 MiB retained online state.

The replay phases took {s['total_replay_seconds']/60:.1f} minutes in total, excluding model startup, metric evaluation and notebook overhead.

## What this establishes

- Same detections across both trackers, all seeds and both repeats, verified by stream hashes.
- All 624 recorded runtime-source hash comparisons match the prepared package.
- All 24 prediction-file hash checks pass; CUDA device inventories show all neural modules frozen on cuda:0.
- Native whole-sequence metric re-evaluation agrees with the uploaded metrics.
- FN, IDF1 and HOTA improve over official ByteTrack, while FP, IDSW, Frag, runtime and memory worsen.
- There was no training during this run. T4 execution does not produce an additional accuracy improvement.
- There is no paired Colab CPU control, so no CPU-to-T4 speedup claim is supported.
- Reused development scenes and a common custom YOLOv8n checkpoint, not an original-paper YOLOX benchmark or independent test. No DanceTrack 0016/0020 was used.

## Korean explanation

T4 GPU에서 전체 파이프라인을 두 번 반복 측정했습니다. 공식 ByteTrack은 프레임당 약 31 ms, V138은 약 147 ms였습니다. FN, IDF1, HOTA 결과는 기존 CPU 실험과 같았습니다. 외형 추출 단계가 전체 시간의 약 65%를 차지했습니다. 따라서 이번 실험은 정확도가 더 좋아진 결과가 아니라, GPU에서도 같은 결과를 재현하고 실행 비용을 확인한 결과입니다. 같은 Colab에서 CPU 실험은 하지 않아 CPU 대비 속도 향상은 주장하지 않았습니다.

## မြန်မာရှင်းလင်းချက်

T4 GPU ပေါ်မှာ full pipeline ကို နှစ်ကြိမ်စမ်းထားပါတယ်။ Official ByteTrack က frame တစ်ခုကို 31 ms ခန့်၊ V138 က 147 ms ခန့် ကြာပါတယ်။ FN၊ IDF1 နဲ့ HOTA ရလဒ်တွေက အရင် CPU စမ်းသပ်မှုနဲ့ တူပါတယ်။ Appearance extraction အဆင့်က စုစုပေါင်းအချိန်ရဲ့ 65% ခန့် ယူပါတယ်။ ဒီ run က accuracy ထပ်ကောင်းလာတာမဟုတ်ဘဲ GPU ပေါ်မှာ ရလဒ်ကို ပြန်ရကြောင်းနဲ့ execution cost ကို အတည်ပြုတာပါ။ Colab တစ်လုံးတည်းပေါ် CPU control မလုပ်ထားလို့ CPU ထက် ဘယ်နှဆမြန်တယ်လို့ မဆိုနိုင်ပါဘူး။
'''
(H/'REPORT.md').write_text(report)
fig,axes=plt.subplots(1,3,figsize=(13.5,4.6))
for ax,title,vals,unit in zip(axes,['Measured full pipeline','Tracking only','CUDA peak allocated'],[[b['pipeline_wall_ms'],p['pipeline_wall_ms']],[b['tracking_only_ms'],p['tracking_only_ms']],[mb['CUDA_peak_allocated_MiB'],mp['CUDA_peak_allocated_MiB']]],['ms/frame','ms/frame','MiB']):
 bars=ax.bar(['Official','V138 primary'],vals,color=['#657889','#287F71'],width=.58);ax.set_title(title,fontweight='bold');ax.set_ylabel(unit+' (lower is better)');ax.set_ylim(0,max(vals)*1.25);ax.spines[['top','right']].set_visible(False)
 for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v+max(vals)*.025,f'{v:.2f}',ha='center',fontweight='bold')
fig.suptitle('Tesla T4 · same YOLO detections · frozen settings',fontsize=15,fontweight='bold');fig.text(.5,.02,'Latency: mean of 2 complete repeats. Memory: maximum CUDA allocation peak across repeats. No Colab CPU control.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.05,1,.93]);fig.savefig(H/'T4_runtime_memory.png',dpi=180)
print(H/'REPORT.md')
