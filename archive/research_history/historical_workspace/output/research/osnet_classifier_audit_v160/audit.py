"""Read-only independent integrity/aggregation audit of the classifier-removal study."""
from pathlib import Path
import ast,datetime,hashlib,json,types
import numpy as np
import pandas as pd
ROOT=Path('/Users/yaminmyataung/Downloads/V138_NoClassifier_T4_20261224_055018')
OLD=Path('/Users/yaminmyataung/Downloads/V138_Kaggle_Official_T4_20261223_213642')
OUT=Path(__file__).resolve().parent;WORK=OUT.parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2)+'\n')
protocol=read(ROOT/'protocol.json');proof=ROOT/'proof';done=read(proof/'COMPLETE.json');codes=read(ROOT/'addon_sha256.json')
assert not list(ROOT.rglob('FAILURE.json'))
assert protocol['device']=='cuda' and protocol['precision']=='FP32' and protocol['OSNet_max_batch']==64 and protocol['max_frames']==0 and protocol['repeats']==4
assert protocol['accuracy_seeds']==[20261201,20261202,20261203] and protocol['timing_seed']==20261203
order=[['combined','no_classifier'],['no_classifier','combined'],['no_classifier','combined'],['combined','no_classifier']];assert protocol['pair_order']==order
assert done['exact_embedding_frame_checks']==2787 and done['exact_tracking_frame_seed_checks']==8361 and done['unused_classifier_calls']==0 and done['OSNet_max_batch_observed']==64
for name,value in codes.items():assert sha(ROOT/'addon_source'/name)==value==sha(WORK/'kaggle_osnet_classifier_v159/code'/name)
meta=read(proof/'classifier_change.json');assert meta['combined']['active_state_SHA256']==meta['no_classifier']['active_state_SHA256']
assert meta['combined']['classifier_parameter_bytes']==8415252 and meta['no_classifier']['classifier_parameter_bytes']==0 and meta['no_classifier']['encoder_parameter_bytes_before']-meta['no_classifier']['encoder_parameter_bytes_after']==8415252
assert meta['combined']['no_CPU_offload'] and meta['no_classifier']['no_CPU_offload']
metrics=pd.read_csv(proof/'tracking/full/metrics.csv');cols=[c for c in metrics if c not in ['variant','sequence']]
prior_matches=0
for s in protocol['accuracy_seeds']:
    a=metrics[metrics.variant==f'Combined_s{s}'].sort_values('sequence');b=metrics[metrics.variant==f'NoClassifier_s{s}'].sort_values('sequence')
    assert a.sequence.tolist()==b.sequence.tolist() and np.array_equal(a[cols].values,b[cols].values)
    for scene in protocol['scenes']:
        p=proof/'tracking/full/MOT17/trackers'/f'Combined_s{s}'/'data'/f'{scene}.txt';q=proof/'tracking/full/MOT17/trackers'/f'NoClassifier_s{s}'/'data'/f'{scene}.txt'
        assert sha(p)==sha(q)
        assert sha(p)==sha(OLD/'reference/tracking/full/MOT17/trackers'/f'Combined_s{s}'/'data'/f'{scene}.txt');prior_matches+=1
matches=pd.read_csv(proof/'tracking/full/CLEAR_matches.csv')
for r in metrics.itertuples():
    q=matches[matches.variant==r.variant]
    if r.sequence!='COMBINED_SEQ':q=q[q.sequence==r.sequence]
    assert len(q)==r.TP and q.IDSW.sum()==r.IDSW
    assert np.isclose(200*r.IDTP/(2*r.IDTP+r.IDFP+r.IDFN),r.IDF1)

# Recompute canonical detection hashes using the audited original hash definition.
tree=ast.parse((ROOT/'addon_source/common_bounded.py').read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='feed_hash')
ns=dict(np=np,json=json,torch=types.SimpleNamespace(Tensor=type('Dummy',(),{})))
exec(compile(ast.Module(body=[fn],type_ignores=[]),'stream_digest','exec'),ns)
streams=read(proof/'input_streams.json')
for r in done['detection_cache_files']:
    assert sha(proof/r['path'])==r['sha256']
    with np.load(proof/r['path']) as z:
        boxes,offsets=z['boxes'],z['offsets'];assert len(offsets)==r['frames']+1 and offsets[0]==0 and offsets[-1]==len(boxes)
        h=hashlib.sha256()
        for a,b in zip(offsets[:-1],offsets[1:]):ns['feed_hash'](h,boxes[a:b])
    assert h.hexdigest()==next(x['detection_hash'] for x in streams if x['scene']==r['scene'])

records=[];hashes=0;hardware=[];scene_rows=[]
paths=[proof]+[ROOT/f'repeat_{i}'/a for i in range(1,5) for a in order[i-1]]
for path in paths:
    p,d=read(path/'STARTED.json'),read(path/'COMPLETE.json');assert sha(path/'STARTED.json')==read(path/'plan_lock.json')['sha256']
    assert p['addon_codes']==codes and d['GT_runtime'] is False and d['predictions_locked_before_GT']
    assert p['original_asset_manifest_sha256']==sha(WORK/'colab_v138_t4/bundle/manifest.json')
    assert p['original_runtime_sha256']==sha(WORK/'colab_v138_t4/bundle/code/run_colab.py')
    evaluation=read(path/'EVALUATION_COMPLETE.json');assert evaluation['native_whole_sequence_combination'] and evaluation['independent_global_IDTP_check'] and evaluation['GT_only_after_prediction_lock']
    hw=read(path/'single_T4_guard.json');assert hw['visible_CUDA_device_count']==1 and hw['CUDA_VISIBLE_DEVICES']=='0' and hw['selected_logical_device']=='cuda:0' and hw['UUID_match_verified'] and hw['GPU_name']=='Tesla T4'
    assert hw['physical_GPU_UUID']==protocol['physical_GPU_UUID'] and hw['normalized_GPU_UUID']==protocol['normalized_GPU_UUID'] and hw['physical_GPU_index']==protocol['physical_GPU_index'];hardware.append(hw)
    for f in d['files']:
        assert sha(path/f['path'])==f['sha256'];hashes+=1
        if path!=proof:assert f['sha256']==sha(proof/f['path'])
    if path==proof:continue
    assert d['all_fresh_detections_and_appearance_exact'] and d['all_outputs_exact_to_proof'] and d['proof_complete_SHA256']==sha(proof/'COMPLETE.json')
    assert read(path/'classifier_change.json')==meta[p['arm']]
    assert read(path/'input_streams.json')==[{k:v for k,v in r.items() if k!='batch_raw_embedding_hash'} for r in streams]
    assert p['seeds']==[20261203] and p['warmup']==10 and p['max_frames']==0 and p['order_position']==order[p['pair_index']-1].index(p['arm'])+1
    t=pd.read_csv(path/'timing_trace.csv');m=pd.read_csv(path/'memory_samples.csv');assert len(t)==2787 and t.in_summary.sum()==2757
    for scene,N in zip(protocol['scenes'],[1050,837,900]):
        g=t[t.scene==scene];assert g.frame.tolist()==list(range(1,N+1)) and g.in_summary.tolist()==[f>10 for f in range(1,N+1)]
        inventory=read(path/f'device_{scene}.json');assert all(r['devices']==['cuda:0'] and r['all_frozen'] for r in inventory)
        g=g[g.in_summary];scene_rows.append(dict(repeat=p['pair_index'],arm=p['arm'],scene=scene,pipeline_ms=g.pipeline_wall_ms.mean(),appearance_ms=g.OSNet_ms.mean()))
    worker=read(path/'worker_pool.json');assert worker['workers']==2 and worker['CUDA_cleanup'] and len(set(worker['worker_thread_ids']))==2
    native=pd.read_csv(path/'tracking/full/metrics.csv').sort_values('sequence').reset_index(drop=True);expected=metrics[metrics.variant==p['methods'][0]].sort_values('sequence').reset_index(drop=True);pd.testing.assert_frame_equal(native,expected)
    u=t[t.in_summary];record=dict(repeat=p['pair_index'],position=p['order_position'],arm=p['arm'],started_utc=p['started_utc'],finished_utc=d['finished_utc'],pipeline_ms=u.pipeline_wall_ms.mean(),appearance_ms=u.OSNet_ms.mean(),p95_ms=u.pipeline_wall_ms.quantile(.95),tracking_update_ms=u.tracking_update_ms.mean())
    for c in ['RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes','retained_CPU_bytes','retained_CUDA_bytes']:record[c]=int(m[c].max())
    record['lifetime_RSS_bytes']=d['process_lifetime_RSS_highwater_bytes_at_exit'];records.append(record)
runs=pd.DataFrame(records).sort_values(['repeat','position']);rr=list(runs.itertuples())
for a,b in zip(rr[:-1],rr[1:]):assert datetime.datetime.fromisoformat(a.finished_utc)<=datetime.datetime.fromisoformat(b.started_utc)
uploaded=pd.read_csv(ROOT/'summary/run_comparison.csv')
for r in runs.itertuples():
    q=uploaded[(uploaded.repeat==r.repeat)&(uploaded.arm==r.arm)].iloc[0]
    assert np.isclose(q.pipeline_ms,r.pipeline_ms) and np.isclose(q.appearance_ms,r.appearance_ms) and np.isclose(q.p95_ms,r.p95_ms)
    for c in ['RSS_sample_bytes','CUDA_peak_allocated_bytes','CUDA_peak_reserved_bytes']:assert q[c]==getattr(r,c)
means=runs.groupby('arm').mean(numeric_only=True);a,b=means.loc['combined'],means.loc['no_classifier'];result=[]
for metric,key,scale,unit in [('Full pipeline','pipeline_ms',1,'ms/frame'),('Appearance','appearance_ms',1,'ms/frame'),('Peak allocated VRAM','CUDA_peak_allocated_bytes',2**20,'MiB'),('Peak reserved VRAM','CUDA_peak_reserved_bytes',2**20,'MiB'),('Sampled max process RAM','RSS_sample_bytes',2**20,'MiB')]:
    x,y=a[key]/scale,b[key]/scale;result.append(dict(metric=metric,Combined=x,NoClassifier=y,delta=y-x,change_pct=100*(y-x)/x,unit=unit))
table=pd.DataFrame(result);table.to_csv(OUT/'VERIFIED_COMPARISON.csv',index=False);runs.to_csv(OUT/'VERIFIED_RUNS.csv',index=False)
paired=[]
for i in range(1,5):
    x=runs[(runs.repeat==i)&(runs.arm=='combined')].iloc[0];y=runs[(runs.repeat==i)&(runs.arm=='no_classifier')].iloc[0]
    paired.append(dict(repeat=i,runtime_change_pct=100*(y.pipeline_ms-x.pipeline_ms)/x.pipeline_ms,allocated_delta_MiB=(y.CUDA_peak_allocated_bytes-x.CUDA_peak_allocated_bytes)/2**20,reserved_delta_MiB=(y.CUDA_peak_reserved_bytes-x.CUDA_peak_reserved_bytes)/2**20,RAM_delta_MiB=(y.RSS_sample_bytes-x.RSS_sample_bytes)/2**20))
pd.DataFrame(paired).to_csv(OUT/'VERIFIED_PAIRS.csv',index=False)
checks=dict(uploaded_folder=str(ROOT),audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),uploaded_files_read_only=True,no_fresh_GPU_run=True,
    source_hashes_verified=len(codes),prediction_hashes_verified=hashes,canonical_detection_cache_hashes_recomputed=3,
    previous_Kaggle_baseline_outputs_byte_identical=prior_matches,all_3_seeds_accuracy_identical=True,
    raw_and_normalized_embeddings_exact_recorded_in_audited_proof=True,checked_tracking_states_exact_recorded=True,
    proof_frames=2787,proof_frame_seed_pairs=8361,classifier_calls=0,active_weights_hashes_equal=True,
    all_8_passes_reproduce_output_and_descriptor_streams=True,same_single_T4_all_9_processes=True,
    chronological_four_balanced_pairs=True,native_CSVs_stable=True,CLEAR_TP_IDSW_counts_and_IDF1_formula_checked=True,
    runtime_and_memory_summaries_recomputed=True,full_HOTA_engine_not_reexecuted_locally=True)
save('AUDIT_CHECKS.json',checks)
lines=['# Verified unused OSNet classifier experiment','',
    'The study passed the recorded full exact-output proof and four balanced paired performance repeats on one physical T4. Local file/hash/trace/aggregation checks passed. This audit did not rerun CUDA inference or the complete HOTA engine.',
    '', '## Main conclusion','',
    '**A small GPU-memory optimization succeeded; a meaningful speed improvement was not demonstrated.** Accuracy and final outputs are unchanged. CPU process RAM increased slightly, so this is not a reduction in every memory category.',
    '', '| Measure | Combined | No classifier | Change |','|---|---:|---:|---:|']
for r in table.itertuples():lines.append(f'| {r.metric} ({r.unit}) | {r.Combined:.3f} | {r.NoClassifier:.3f} | {r.delta:+.3f} ({r.change_pct:+.3f}%) |')
lines.extend(['','Values are means of four per-run warmed pipeline means or per-run maximum samples/peaks. RAM is sampled process RSS; GPU allocated/reserved is not total device/context VRAM.',
    '', '## Repeat consistency','',
    'Peak allocated VRAM decreased by6.667MiB and peak reserved VRAM by16MiB in **all four pairs**. Pipeline latency was faster in2/4pairs and slower in2/4. Pair changes were+0.568%,+0.228%,−0.316%,−0.906%. The ratio-of-means reduction of0.108% is too small and inconsistent to call a demonstrated speedup. Four pairs are descriptive,not a significance test.',
    '', 'The actual discarded parameter storage is8.025410MiB. Measured peak allocated reduction is6.667MiB,which need not equal parameter size: peak memory includes all simultaneously live tensors and allocator/workspace effects. Reserved caching fell16MiB. Do not add these two savings together; allocated and reserved are overlapping measures.',
    '', 'CPU process RSS increased in4/4pairs,by a mean19.09MiB (about1.10%). This does not mean classifier weights were offloaded: the audited code discards them on CPU before GPU transfer. RSS includes allocator,Python/native-library and startup/cache effects. These data do not identify a single cause of the RAM increase.',
    '', '## Exact correctness and accuracy','',
    'Proof covers2,787frames across full MOT17-04/05/11 and all3seeds,8,361frame/seed checks. Audited proof code checks exact batch inputs/shapes/order,raw embeddings,normalized descriptors,final outputs and selected KF/alias state; classifier invocation count is0. Active weight fingerprints match. Every timed pass independently reproduces proof detections,normalized descriptor-stream hashes and output-file hashes,followed by identical native accuracy.',
    '', 'Primary seed20261203: FN24,519; FP4,299; IDSW132; Frag496; IDF164.914498; HOTA52.066470 in both variants. All3same-seed metric rows match. All9baseline scene/seed output files also match the prior uploaded Kaggle V138 comparison byte-for-byte. Prior output-based position-error results therefore remain unchanged under the same evaluator; position diagnostics were not rerun here.',
    '', '## Recommendation','',
    'Keep the no-classifier variant as an optional memory-optimized deployment of the same Combined V138 scientific model if GPU-memory reduction is the priority. Label it “Combined V138, unused OSNet classifier removed.” Do not present it as new training,an accuracy improvement,a meaningful runtime speedup,or lower total memory across CPU and GPU.',
    '', 'For a future runtime experiment,the appearance stage still costs about71.28ms/frame (roughly57.9%of the pipeline). This ablation confirms that deleting an already-skipped classifier does not remove that computation. A separate bounded CPU-preprocessing/inference overlap test is a more relevant candidate; exactness and resource tradeoffs would need their own validation.',
    '', 'Do not combine this session’s resource values with the previous Kaggle or Colab sessions. In particular,use the same-session275.446MiB Combined allocated baseline here,rather than the earlier288.556MiB baseline from another VM. The different session hardware UUIDs are recorded.',
    '', '## Suggested paper sentence','',
    '> Removing the unused OSNet classification head preserved all tested outputs and accuracy across three seeds. Four paired T4 repeats reduced peak allocated and reserved GPU memory by6.67MiB and16MiB,respectively. Runtime was effectively unchanged,while sampled CPU RSS increased by about19.09MiB.',
    '', '## Audit evidence','',
    f'{len(codes)} source hashes,{hashes} prediction-file hashes,3canonical cache hashes,all per-run stream fingerprints,locked plans,hardware identity,actual run order,native metric consistency,exported CLEAR counts,IDF1 arithmetic and timing/memory aggregates were checked. Raw GPU embeddings were not saved as arrays in the results; their equality is established by the recorded proof checks and audited source,not a new local GPU recomputation. Original uploaded files were read only.'])
(OUT/'VERIFIED_REPORT.md').write_text('\n'.join(lines)+'\n')
print(table.to_string(index=False));print('\nAUDIT PASSED:',OUT)
