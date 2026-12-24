"""Offline FN/FP stage diagnostics; frozen six-floor tracker and .08 caches."""
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'threshold_008_study'
spec=importlib.util.spec_from_file_location('failure_parent',PARENT/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
OUT=HERE/'results'
TOL=1e-9
REASONS=[
 'matched',
 'no_cached_box_iou05_at_008',
 'support_only_below_score_floor',
 'support_exported_but_clear_unmatched',
 'support_exported_but_removed_in_preprocessing',
 'unused_high_box_birth_confirmation_wait',
 'unused_low_has_active_edge_assignment_competition',
 'unused_low_prior_gt_track_lost_iou_eligible',
 'unused_low_overlaps_unconfirmed_track',
 'unused_low_active_pool_but_no_iou_edge',
 'unused_low_no_active_confirmed_track',
]
CODE={s:i for i,s in enumerate(REASONS)}

def xyxy(boxes):
    out=boxes.copy()
    np.add(boxes[:,0],boxes[:,2],out=out[:,2])
    np.add(boxes[:,1],boxes[:,3],out=out[:,3])
    return out

def iou(a,b):
    """Explicit out= arithmetic avoids the observed runtime large-array add issue."""
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    left=np.maximum(a[:,None,:2],b[None,:,:2])
    right=np.minimum(a[:,None,2:],b[None,:,2:])
    wh=np.empty_like(left);np.subtract(right,left,out=wh);np.maximum(wh,0,out=wh)
    inter=wh[:,:,0]*wh[:,:,1]
    aa=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]);bb=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    union=np.empty_like(inter);np.add(aa[:,None],bb[None,:],out=union);np.subtract(union,inter,out=union)
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)

def max_cardinality(edges):
    if not edges.size or not edges.any():return 0
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(edges),perm_type='column')>=0))

def controls():
    a=np.array([[0.,0.,10.,10.],[5.,0.,15.,10.]])
    saved=a.copy();v=iou(a,a)
    assert np.array_equal(a,saved) and np.allclose(v,[[1,1/3],[1/3,1]])
    assert max_cardinality(np.array([[True],[True]]))==1
    assert max_cardinality(np.array([[True,True],[True,False]]))==2

def score_band(score):
    if score<.10:return '008_to_010'
    if score<.12:return '010_to_012'
    if score<.125:return '012_to_0125'
    if score<.13:return '0125_to_013'
    if score<.15:return '013_to_015'
    if score<.60:return '015_to_060'
    return 'high_060_plus'

def write(name,rows):
    c.c.c.write(OUT/name,rows)

def main():
    controls();cv2.setNumThreads(2)
    core=c.prepare_adapter();assert c.controls(core);c.m.verify_frozen_sources()
    OUT.mkdir(parents=True,exist_ok=True)
    reference={(r['benchmark'],r['sequence'],r['variant']):r for r in csv.DictReader((c.OUT/'metrics.csv').open())}
    plan=dict(scope='Offline descriptive diagnostics for six previously evaluated fixed score floors on inspected MOT17/MOT20 development data.',
        ground_truth='Only offline CLEAR outcome labels and diagnostic support; never passed to tracking.',
        actual_metrics='Exact existing TrackEval pedestrian preprocessing and CLEAR matches. Diagnostic replays must reproduce every raw saved output.',
        support='Evaluated GT pedestrians vs raw post-NMS .08 cache at IoU >=.5 (1e-9 numerical tolerance). A supporting box is potential geometry, not proof of correct physical identity.',
        detection_limit='No support means no sufficiently overlapping cached box at score >=.08; can include below-.08 filtering, class filtering, NMS, localization or missing detection. These causes cannot be separated from this cache.',
        oracle='Optimistic maximum-cardinality one-to-one GT/cache matching; ignores identity and online feasibility, keeps raw candidates including those potentially ignored as distractors. Diagnostic capacity, not measured detector precision or achievable tracking.',
        fn_order=REASONS[1:],
        hierarchy='Each actual CLEAR FN receives exactly one label in the stated order. Multiple mechanisms can coexist; this is not unique causal blame.',
        lifecycle='Lost label requires the last CLEAR-matched ID for that GT to be retained, confirmed, last_seen < frame-1, not consumed by high matching, with predicted IoU >=.5 to an unused low box.',
        fp='Actual kept CLEAR FP outputs grouped by score and overlap to evaluated GT; no-nearby-GT is not proof of background false detection.',
        unchanged='No model, tracker, confidence, matching or lifecycle interventions; diagnostic tracing only.',
        sources={str(p):c.m.study.sha256(p) for p in (Path(__file__),c.ADAPTER,PARENT/'run.py',c.c.c.BASE/'identity_safe.py')})
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:c.m.study.save_json(path,plan)
    summaries=[];fn_rows=[];fp_rows=[];bands=[];examples=[];transitions=[];replay_checks={}
    combined_counts=defaultdict(Counter);combined_fp=defaultdict(Counter);combined_bands=defaultdict(Counter)
    plain=core.assign
    for benchmark,root,infos in c.m.datasets():
        cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/'gt'),TRACKERS_FOLDER=str(c.OUT/benchmark/'trackers'),
            TRACKERS_TO_EVAL=list(c.FLOORS),BENCHMARK=benchmark,SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,
            DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={i['name']:i['frames'] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info['name'];boxes,offsets=c.load_cache(benchmark,info)
            gtfile=np.loadtxt(root/'gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
            visibility={(int(r[0]),int(r[1])):float(r[8]) for r in gtfile if r[6]!=0 and r[7]==1}
            codes_by_variant={};template_ids=None;gt_frames=[];gt_original_ids=[]
            for name,floor in c.FLOORS.items():
                raw=dataset.get_raw_seq_data(name,scene)
                data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
                matches=[{} for _ in range(info['frames'])]
                metric=metrics[0]
                metric.observe_match=lambda f,t,g,i,s:matches[f-1].__setitem__(g,(t,i,s))
                result=metric.eval_sequence(data)
                ref=reference[benchmark,scene,name]
                for k,field in [('FP','CLR_FP'),('FN','CLR_FN'),('IDSW','IDSW'),('Frag','Frag')]:
                    assert int(result[field])==int(ref[k]),(benchmark,scene,name,k)
                class Fixed(core.Tracker):
                    def score_floor(self,track):return floor
                tracker=Fixed('fixed-010',buffer=info['fps'],birth_threshold=.60,confirmation_floor=.60,low_recovery_gap=0)
                trace={};object_indices={}
                def traced_assign(tracks,dets,predictions,min_iou,min_scores):
                    if min_iou==.30:
                        trace['retained']={t.id:dict(confirmed=t.confirmed,last_seen=t.last_seen,prediction=predictions[t.id].copy()) for t in tracks}
                    if min_iou==.50:
                        trace['active_count']=len(tracks)
                        trace['active_ids']={t.id for t in tracks}
                        if tracks and dets:
                            overlap=core.iou_matrix(np.stack([predictions[t.id] for t in tracks]),np.stack([d.xyxy for d in dets]))
                            allowed=(overlap>=.50)&(np.array([d.score for d in dets])[None]>=np.array(min_scores)[:,None])
                            trace['eligible_unused_candidates']={object_indices[id(d)] for j,d in enumerate(dets) if allowed[:,j].any()}
                    return plain(tracks,dets,predictions,min_iou,min_scores)
                core.assign=traced_assign
                counts=Counter();fp_counts=Counter();band_counts=Counter();count_codes=[]
                last_gt_track={};oracle_count=0;support_count=0;cache008_support=0
                missing_overlap=Counter();seen_examples=Counter();ids_flat=[];fn_lowvis=Counter()
                for frame,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                    current=boxes[a:b]
                    dets=[core.Detection(d[:4].copy(),float(d[4])) for d in current]
                    object_indices={id(d):j for j,d in enumerate(dets)}
                    trace.clear();trace.update(active_count=0,active_ids=set(),eligible_unused_candidates=set())
                    observations=tracker.update(dets)
                    exported={object_indices[id(o.detection)]:o for o in observations}
                    obs_by_id={o.track_id:o for o in observations}
                    outboxes=np.array([[*o.detection.xyxy[:2],*(o.detection.xyxy[2:]-o.detection.xyxy[:2])] for o in observations]).reshape(-1,4)
                    assert np.array_equal(np.array([o.track_id for o in observations]),raw['tracker_ids'][frame-1])
                    assert np.array_equal(outboxes,raw['tracker_dets'][frame-1])
                    assert np.array_equal(np.array([o.detection.score for o in observations]),raw['tracker_confidences'][frame-1])
                    gt_ids=data['original_gt_ids'][frame-1]
                    gt_boxes=xyxy(data['gt_dets'][frame-1])
                    overlap=iou(gt_boxes,current[:,:4])
                    supported=overlap>=.50-TOL
                    eligible=supported&(current[:,4][None]>=floor)
                    score_eligible=support_count+int(np.count_nonzero(eligible.any(axis=1)))
                    support_count=score_eligible
                    cache008_support+=int(np.count_nonzero(supported.any(axis=1)))
                    capacity=max_cardinality(eligible)
                    assert capacity>=len(matches[frame-1]),(scene,name,frame,'oracle below actual matches')
                    oracle_count+=capacity
                    kept=set(map(int,data['original_tracker_ids'][frame-1]))
                    tp_ids={v[0] for v in matches[frame-1].values()}
                    high_used={o.track_id for o in observations if o.stage=='high'}
                    retained=trace['retained']
                    new_tracks=set(t.id for t in tracker.tracks)-set(retained)
                    assert len(new_tracks)==sum(d.score>=.60 and j not in exported for j,d in enumerate(dets))
                    for gi,gid_raw in enumerate(gt_ids):
                        gid=int(gid_raw);ids_flat.append((frame,gid))
                        if gid in matches[frame-1]:
                            count_codes.append(0);counts['matched']+=1
                            continue
                        counts['FN']+=1
                        good=np.flatnonzero(supported[gi]);accepted=np.flatnonzero(eligible[gi])
                        unused=[int(j) for j in accepted if int(j) not in exported]
                        prior_id=last_gt_track.get(gid)
                        prior=retained.get(prior_id)
                        prior_status=('never_clear_matched' if prior_id is None else ('not_retained' if prior is None else ('assigned_high' if prior_id in high_used else ('active' if prior['last_seen']==frame-1 else 'lost'))))
                        if not len(good):
                            reason=REASONS[1]
                            best=float(overlap[gi].max()) if len(current) else 0.
                            missing_overlap['best_iou_010_to_050' if best>=.10 else 'best_iou_below_010']+=1
                        elif not len(accepted):reason=REASONS[2]
                        elif not unused:
                            reason=REASONS[3] if any(exported[int(j)].track_id in kept for j in accepted) else REASONS[4]
                        elif any(current[j,4]>=.60 for j in unused):reason=REASONS[5]
                        elif any(j in trace['eligible_unused_candidates'] for j in unused):reason=REASONS[6]
                        elif prior is not None and prior['confirmed'] and prior['last_seen']<frame-1 and prior_id not in high_used and (iou(prior['prediction'][None],current[unused,:4])>=.50-TOL).any():reason=REASONS[7]
                        else:
                            tentative=[v['prediction'] for tid,v in retained.items() if not v['confirmed'] and tid not in high_used]
                            if tentative and (iou(np.stack(tentative),current[unused,:4])>=.50-TOL).any():reason=REASONS[8]
                            elif trace['active_count']:reason=REASONS[9]
                            else:reason=REASONS[10]
                        counts[reason]+=1;counts['prior_status_'+prior_status]+=1
                        if visibility[frame,gid]<.3:fn_lowvis[reason]+=1
                        count_codes.append(CODE[reason])
                        if seen_examples[reason]<2:
                            seen_examples[reason]+=1
                            best_j=int(np.argmax(overlap[gi])) if len(current) else None
                            examples.append(dict(benchmark=benchmark,sequence=scene,variant=name,threshold=floor,frame=frame,gt_id=gid,
                                reason=reason,gt_xyxy=gt_boxes[gi].tolist(),gt_visibility=visibility[frame,gid],
                                best_cached_iou=float(overlap[gi,best_j]) if best_j is not None else 0.,
                                best_cached_score=float(current[best_j,4]) if best_j is not None else None,
                                best_cached_box=current[best_j,:4].tolist() if best_j is not None else None,
                                prior_track_id=prior_id,prior_status=prior_status,active_track_count=trace['active_count'],
                                supporting_boxes=len(good),eligible_supporting_boxes=len(accepted),unused_eligible_boxes=len(unused)))
                    for tid,o in obs_by_id.items():
                        band=score_band(o.detection.score)
                        outcome='removed_in_preprocessing' if tid not in kept else ('TP' if tid in tp_ids else 'FP')
                        band_counts[band,outcome]+=1
                        if outcome=='FP':
                            j=object_indices[id(o.detection)]
                            best=float(overlap[:,j].max()) if len(gt_ids) else 0.
                            label='FP_iou05_support_but_unmatched' if best>=.50-TOL else ('FP_partial_overlap_010_to_050' if best>=.10 else 'FP_no_nearby_evaluated_gt')
                            fp_counts[label]+=1
                    last_gt_track.update({int(g):v[0] for g,v in matches[frame-1].items()})
                core.assign=plain
                assert counts['FN']==int(ref['FN']) and sum(counts[r] for r in REASONS[1:])==int(ref['FN'])
                assert sum(fp_counts.values())==int(ref['FP'])
                assert sum(v for (band,outcome),v in band_counts.items() if outcome=='TP')==int(result['CLR_TP'])
                assert np.count_nonzero(np.asarray(count_codes))==int(ref['FN'])
                if template_ids is None:template_ids=ids_flat
                else:assert template_ids==ids_flat
                codes_by_variant[name]=np.asarray(count_codes,dtype=np.uint8)
                replay_checks[f'{benchmark}/{scene}/{name}']=True
                summary=dict(benchmark=benchmark,sequence=scene,variant=name,threshold=floor,
                    evaluated_gt=int(data['num_gt_dets']),TP=int(result['CLR_TP']),FN=int(ref['FN']),FP=int(ref['FP']),IDSW=int(ref['IDSW']),Frag=int(ref['Frag']),
                    cache008_any_box_support=cache008_support,threshold_any_box_support=support_count,optimistic_one_to_one_capacity=oracle_count,
                    residual_to_optimistic_capacity=oracle_count-int(result['CLR_TP']),**{r:counts[r] for r in REASONS[1:]},**missing_overlap,
                    **{k:v for k,v in counts.items() if k.startswith('prior_status_')})
                summaries.append(summary)
                combined_counts[benchmark,name].update({k:v for k,v in summary.items() if k not in ('benchmark','sequence','variant','threshold')})
                for reason in REASONS[1:]:
                    fn_rows.append(dict(benchmark=benchmark,sequence=scene,variant=name,threshold=floor,reason=reason,count=counts[reason],low_visibility_count=fn_lowvis[reason],pct_of_fn=100*counts[reason]/int(ref['FN'])))
                for reason,value in fp_counts.items():
                    fp_rows.append(dict(benchmark=benchmark,sequence=scene,variant=name,threshold=floor,reason=reason,count=value))
                    combined_fp[benchmark,name][reason]+=value
                for (band,outcome),value in band_counts.items():
                    bands.append(dict(benchmark=benchmark,sequence=scene,variant=name,threshold=floor,score_band=band,outcome=outcome,count=value))
                    combined_bands[benchmark,name][band,outcome]+=value
                print(benchmark,scene,name,'FN/FP labelled; exact replay and CLEAR checks pass',flush=True)
            baseline=codes_by_variant['fixed010']
            for name,values in codes_by_variant.items():
                if name=='fixed010':continue
                counter=Counter(zip(baseline.tolist(),values.tolist()))
                for (before,after),value in counter.items():
                    transitions.append(dict(benchmark=benchmark,sequence=scene,variant=name,threshold=c.FLOORS[name],baseline_reason=REASONS[before],new_reason=REASONS[after],count=value))
            arrays=OUT/'observation_codes';arrays.mkdir(exist_ok=True)
            np.savez_compressed(arrays/(scene+'.npz'),**codes_by_variant,frame_gt=np.asarray(template_ids,dtype=np.int64))
            write('scene_summary.csv',summaries)
            write('fn_reasons.csv',fn_rows)
            write('fp_reasons.csv',fp_rows)
            write('score_band_outcomes.csv',bands)
            write('transitions_vs_010.csv',transitions)
            c.m.study.save_json(OUT/'examples.json',examples)
    combined=[]
    for (benchmark,name),values in combined_counts.items():
        row=dict(benchmark=benchmark,sequence='COMBINED_SEQ',variant=name,threshold=c.FLOORS[name],**values)
        ref=reference[benchmark,'COMBINED_SEQ',name]
        for k in ('FN','FP','IDSW','Frag'):assert row[k]==int(ref[k])
        assert sum(row[r] for r in REASONS[1:])==row['FN']
        combined.append(row)
    write('combined_summary.csv',combined)
    write('combined_fp_reasons.csv',[dict(benchmark=b,variant=n,threshold=c.FLOORS[n],reason=r,count=v) for (b,n),counter in combined_fp.items() for r,v in counter.items()])
    write('combined_score_band_outcomes.csv',[dict(benchmark=b,variant=n,threshold=c.FLOORS[n],score_band=band,outcome=o,count=v) for (b,n),counter in combined_bands.items() for (band,o),v in counter.items()])
    c.m.verify_frozen_sources()
    c.m.study.save_json(OUT/'checks.json',dict(all_66_scene_replays_exact=replay_checks,all_clear_metrics_match=True,fn_partition_sums_match=True,fp_partition_sums_match=True,
        oracle_capacity_not_below_actual_TP=True,all_GT_observation_orders_equal=True,frozen_original_sources_unchanged=True,source_sha256=c.m.study.sha256(Path(__file__))))
    print('PASS: 66 exact replays; 12 combined FN/FP partitions; optimistic coverage checks.',flush=True)

if __name__=='__main__':main()
