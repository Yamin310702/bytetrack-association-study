"""Describe remaining CLEAR IDSW state patterns and per-GT fragmentation changes."""
from collections import Counter,defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('remaining_audit_context',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
OUT=c.OUT
METHODS=('mot_ablation_pipeline','confirmed_first_score')

def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(METHODS),
        BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={s:i['validation_frames'] for s,i in split.items()})
    dataset=cls(cfg);switches=[];fragments=[];per_gt=[];summary=[];counts=Counter()
    for scene,info in split.items():
        frag_by_method={}
        for method in METHODS:
            raw=dataset.get_raw_seq_data(method,scene);data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
            matches=[{} for _ in range(info['validation_frames'])]
            metrics[0].observe_match=lambda f,t,g,i,s:matches[f-1].__setitem__(g,(t,i,s))
            result=metrics[0].eval_sequence(data)
            last_gt={};last_seen={};last_gt_frame={};starts=Counter();prior_gt_set=set();switch_count=0
            for frame,matched in enumerate(matches,1):
                current_raw=set(map(int,raw['tracker_ids'][frame-1]))
                for g,(tid,overlap,switched) in matched.items():
                    previous=last_gt.get(g)
                    if switched:
                        switch_count+=1;assert previous is not None and previous in last_seen
                        age=frame-last_seen[previous]-1
                        old_status='active' if age==0 else ('retained_lost' if age<=info['fps'] else 'expired')
                        new_status='first_export' if tid not in last_seen else ('active' if last_seen[tid]==frame-1 else 'retained_lost')
                        pattern=old_status+'__to__'+new_status
                        counts[method,pattern]+=1
                        switches.append(dict(sequence=scene,method=method,validation_frame=frame,
                            original_frame=info['first_original_frame']+frame-1,gt_id=g,
                            previous_track_id=previous,new_track_id=tid,old_track_status=old_status,new_track_status=new_status,
                            old_track_also_exported_this_frame=previous in current_raw,
                            frames_since_old_export=frame-last_seen[previous],gt_iou=overlap,pattern=pattern))
                # Match the exact CLEAR fragmentation update, including skip branches.
                if len(data['gt_ids'][frame-1]) and len(data['tracker_ids'][frame-1]):
                    current_gt=set(matched)
                    for g in current_gt-prior_gt_set:
                        starts[g]+=1
                        if starts[g]>=2:
                            tid=matched[g][0]
                            fragments.append(dict(sequence=scene,method=method,gt_id=g,
                                resume_validation_frame=frame,resume_original_frame=info['first_original_frame']+frame-1,
                                previous_matched_validation_frame=last_gt_frame[g],missed_frames=frame-last_gt_frame[g]-1,
                                previous_track_id=last_gt[g],resumed_track_id=tid,same_id=last_gt[g]==tid))
                    prior_gt_set=current_gt
                last_gt.update({g:v[0] for g,v in matched.items()})
                last_gt_frame.update({g:frame for g in matched})
                last_seen.update({tid:frame for tid in current_raw})
            by_gt={g:max(n-1,0) for g,n in starts.items()}
            assert switch_count==int(result['IDSW'])
            assert sum(by_gt.values())==int(result['Frag']),(scene,method,'fragment count mismatch')
            frag_by_method[method]=by_gt
            summary.append(dict(sequence=scene,method=method,IDSW=switch_count,Frag=sum(by_gt.values())))
        old,new=(frag_by_method[m] for m in METHODS)
        for gid in sorted(set(old)|set(new)):
            if old.get(gid,0)!=new.get(gid,0):
                per_gt.append(dict(sequence=scene,gt_id=gid,baseline_frag=old.get(gid,0),refined_frag=new.get(gid,0),delta=new.get(gid,0)-old.get(gid,0)))
        print(scene,'IDSW patterns and fragmentation events validated',flush=True)
    c.c.write(OUT/'remaining_IDSW_events.csv',switches)
    c.c.write(OUT/'remaining_IDSW_patterns.csv',[dict(method=m,pattern=p,count=n) for (m,p),n in counts.items()])
    c.c.write(OUT/'remaining_fragment_events.csv',fragments)
    c.c.write(OUT/'fragmentation_changes_by_GT.csv',per_gt)
    c.c.write(OUT/'remaining_event_summary.csv',summary)
    notes=dict(scope='Offline descriptive state patterns, not unique physical causes. Same strong detector input for both methods.',
        states='Track export history and exact configured retention; first_export is first confirmed exported output, not first internal birth. Old retained_lost has not exported in the preceding frame.',
        mapping='Validation frames start at 1; original frame = first_original_frame + validation_frame - 1.',
        validation='All IDSW/Frag event totals exactly reproduce CLEAR for both methods and all 7 scenes.',
        GT_use='Offline evaluation only, no GT enters tracking.',source_sha256=c.m.study.sha256(Path(__file__)))
    c.m.study.save_json(OUT/'remaining_audit_notes.json',notes)
    for row in per_gt:
        if row['sequence']=='MOT17-02-FRCNN':print(row)
    print('Refined IDSW patterns:',dict((p,n) for (m,p),n in counts.items() if m=='confirmed_first_score'))

if __name__=='__main__':main()
