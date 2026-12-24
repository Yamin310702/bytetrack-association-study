# Verified unused OSNet classifier experiment

The study passed the recorded full exact-output proof and four balanced paired performance repeats on one physical T4. Local file/hash/trace/aggregation checks passed. This audit did not rerun CUDA inference or the complete HOTA engine.

## Main conclusion

**A small GPU-memory optimization succeeded; a meaningful speed improvement was not demonstrated.** Accuracy and final outputs are unchanged. CPU process RAM increased slightly, so this is not a reduction in every memory category.

| Measure | Combined | No classifier | Change |
|---|---:|---:|---:|
| Full pipeline (ms/frame) | 123.274 | 123.141 | -0.133 (-0.108%) |
| Appearance (ms/frame) | 71.345 | 71.282 | -0.062 (-0.087%) |
| Peak allocated VRAM (MiB) | 275.446 | 268.779 | -6.667 (-2.420%) |
| Peak reserved VRAM (MiB) | 354.000 | 338.000 | -16.000 (-4.520%) |
| Sampled max process RAM (MiB) | 1742.700 | 1761.787 | +19.087 (+1.095%) |

Values are means of four per-run warmed pipeline means or per-run maximum samples/peaks. RAM is sampled process RSS; GPU allocated/reserved is not total device/context VRAM.

## Repeat consistency

Peak allocated VRAM decreased by6.667MiB and peak reserved VRAM by16MiB in **all four pairs**. Pipeline latency was faster in2/4pairs and slower in2/4. Pair changes were+0.568%,+0.228%,−0.316%,−0.906%. The ratio-of-means reduction of0.108% is too small and inconsistent to call a demonstrated speedup. Four pairs are descriptive,not a significance test.

The actual discarded parameter storage is8.025410MiB. Measured peak allocated reduction is6.667MiB,which need not equal parameter size: peak memory includes all simultaneously live tensors and allocator/workspace effects. Reserved caching fell16MiB. Do not add these two savings together; allocated and reserved are overlapping measures.

CPU process RSS increased in4/4pairs,by a mean19.09MiB (about1.10%). This does not mean classifier weights were offloaded: the audited code discards them on CPU before GPU transfer. RSS includes allocator,Python/native-library and startup/cache effects. These data do not identify a single cause of the RAM increase.

## Exact correctness and accuracy

Proof covers2,787frames across full MOT17-04/05/11 and all3seeds,8,361frame/seed checks. Audited proof code checks exact batch inputs/shapes/order,raw embeddings,normalized descriptors,final outputs and selected KF/alias state; classifier invocation count is0. Active weight fingerprints match. Every timed pass independently reproduces proof detections,normalized descriptor-stream hashes and output-file hashes,followed by identical native accuracy.

Primary seed20261203: FN24,519; FP4,299; IDSW132; Frag496; IDF164.914498; HOTA52.066470 in both variants. All3same-seed metric rows match. All9baseline scene/seed output files also match the prior uploaded Kaggle V138 comparison byte-for-byte. Prior output-based position-error results therefore remain unchanged under the same evaluator; position diagnostics were not rerun here.

## Recommendation

Keep the no-classifier variant as an optional memory-optimized deployment of the same Combined V138 scientific model if GPU-memory reduction is the priority. Label it “Combined V138, unused OSNet classifier removed.” Do not present it as new training,an accuracy improvement,a meaningful runtime speedup,or lower total memory across CPU and GPU.

For a future runtime experiment,the appearance stage still costs about71.28ms/frame (roughly57.9%of the pipeline). This ablation confirms that deleting an already-skipped classifier does not remove that computation. A separate bounded CPU-preprocessing/inference overlap test is a more relevant candidate; exactness and resource tradeoffs would need their own validation.

Do not combine this session’s resource values with the previous Kaggle or Colab sessions. In particular,use the same-session275.446MiB Combined allocated baseline here,rather than the earlier288.556MiB baseline from another VM. The different session hardware UUIDs are recorded.

## Suggested paper sentence

> Removing the unused OSNet classification head preserved all tested outputs and accuracy across three seeds. Four paired T4 repeats reduced peak allocated and reserved GPU memory by6.67MiB and16MiB,respectively. Runtime was effectively unchanged,while sampled CPU RSS increased by about19.09MiB.

## Audit evidence

26 source hashes,42 prediction-file hashes,3canonical cache hashes,all per-run stream fingerprints,locked plans,hardware identity,actual run order,native metric consistency,exported CLEAR counts,IDF1 arithmetic and timing/memory aggregates were checked. Raw GPU embeddings were not saved as arrays in the results; their equality is established by the recorded proof checks and audited source,not a new local GPU recomputation. Original uploaded files were read only.
