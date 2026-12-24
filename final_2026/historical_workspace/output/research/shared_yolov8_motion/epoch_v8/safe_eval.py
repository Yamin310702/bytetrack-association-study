"""TrackEval identity safe allocation + independent overlap-assignment oracle.

This environment: Python3.14.3/NumPy1.26.4. Large a+b mutates a; explicit
np.add(...,out=new) prevents corruption of native FN matrix. No source edits.
"""
import study as s
import json,numpy as np,sys
from scipy.optimize import linear_sum_assignment

def evaluate(root,split,methods):
    loader=s.base.prior.module('epoch_safe_eval_loader',s.base.ROOT/'stage2_score_experiment/run.py')
    vendor=s.base.ROOT/'custom_opencv_tracker/full_video_study/vendor'
    dsclass,oldmetrics=loader.evaluator_modules(vendor)
    def patch(code):
        return loader.replace_once(code,'        match_rows, match_cols = linear_sum_assignment(fn_mat + fp_mat)',
            '        safe_cost = np.add(fn_mat, fp_mat, out=np.empty_like(fn_mat))\n        match_rows, match_cols = linear_sum_assignment(safe_cost)')
    identity=loader.load_module('trackeval.metrics.identity',vendor/'trackeval/metrics/identity.py',patch)
    metrics=[oldmetrics[0],oldmetrics[1],identity.Identity({'PRINT_CONFIG':False})]
    cfg=dsclass.get_default_dataset_config();cfg.update(GT_FOLDER=str(s.base.ROOT/'detector_pipeline_swap/results/common_gt'),
        TRACKERS_FOLDER=str(root/'MOT17/trackers'),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,
        DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={name:v['validation_frames'] for name,v in split.items()})
    ds=dsclass(cfg);rows=[];frames=[];matches=[];oracle=[]
    for method in methods:
        results={m.get_name():{} for m in metrics}
        for scene in split:
            path=root/'MOT17/trackers'/method/'data'/f'{scene}.txt';assert s.digest(path)==json.loads(path.with_suffix('.json').read_text())['prediction_sha256']
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');hits={}
            def observe(f,t,g,ov,switched):hits.setdefault(int(f),[]).append((int(t),int(g),float(ov),bool(switched)))
            metrics[0].observe_match=observe
            for metric in metrics:results[metric.get_name()][scene]=metric.eval_sequence(data)
            # Equivalent identity objective without native expanded FN/FP matrix.
            counts=np.zeros((data['num_gt_ids'],data['num_tracker_ids']),dtype=np.int64)
            for gt,tr,similarity in zip(data['gt_ids'],data['tracker_ids'],data['similarity_scores']):
                gi,ti=np.nonzero(similarity>=.5);np.add.at(counts,(gt[gi],tr[ti]),1)
            negative=np.negative(counts,out=np.empty_like(counts));a,b=linear_sum_assignment(negative)
            tp=int(counts[a,b].sum());native=results['Identity'][scene]
            assert tp==native['IDTP'],(method,scene,tp,native)
            assert native['IDFN']==data['num_gt_dets']-tp and native['IDFP']==data['num_tracker_dets']-tp
            assert all(native[k]>=0 for k in ['IDTP','IDFP','IDFN'])
            oracle.append(dict(variant=method,sequence=scene,independent_IDTP=tp,safe_native_exact=True))
            totals=dict(FP=0,FN=0,IDSW=0)
            for f in range(1,split[scene]['validation_frames']+1):
                h=hits.get(f,[]);q=dict(sequence=scene,variant=method,frame=f,TP=len(h),FP=len(data['tracker_ids'][f-1])-len(h),FN=len(data['gt_ids'][f-1])-len(h),IDSW=sum(v[3] for v in h));frames.append(q)
                for k in totals:totals[k]+=q[k]
                matches.extend(dict(sequence=scene,variant=method,frame=f,track_id=t,gt_id=g,IoU=ov,IDSW=sw) for t,g,ov,sw in h)
            clear=results['CLEAR'][scene]
            for k,v in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW')]:assert totals[k]==int(clear[v])
        for metric in metrics:results[metric.get_name()]['COMBINED_SEQ']=metric.combine_sequences(results[metric.get_name()])
        for scene in list(split)+['COMBINED_SEQ']:
            clear,hota,ident=[results[n][scene] for n in ['CLEAR','HOTA','Identity']]
            rows.append(dict(sequence=scene,variant=method,IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])),
                IDSW=int(clear['IDSW']),FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),Frag=int(clear['Frag']),IDTP=int(ident['IDTP']),IDFP=int(ident['IDFP']),IDFN=int(ident['IDFN'])))
        print(root.name,method,'IDF1',round(rows[-1]['IDF1'],4),'HOTA',round(rows[-1]['HOTA'],4),flush=True)
    combined=[r for r in rows if r['sequence']=='COMBINED_SEQ']
    s.write(root/'metrics.csv',rows);s.write(root/'combined_metrics.csv',combined);s.write(root/'frame_audit.csv',frames);s.write(root/'CLEAR_matches.csv',matches)
    s.write(root/'independent_identity.csv',oracle)
    s.save(root/'metric_checks.json',dict(explicit_new_cost_allocation=True,all_identity_counts_nonnegative=True,
        all_sequence_IDTP_IDFP_IDFN_equal_independent_max_overlap=True,oracle_cases=len(oracle),methods=methods,
        same_native_CLEAR_HOTA_algorithms=True,python=sys.version.split()[0],numpy=np.__version__))
    return combined
