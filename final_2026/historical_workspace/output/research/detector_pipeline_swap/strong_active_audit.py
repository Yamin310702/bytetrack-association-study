"""Paired CLEAR outcomes for strong-active versus the previous refined tracker."""
from collections import Counter,defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('strong_active_audit_context',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)
OUT=c.OUT;METHODS=('confirmed_first_score','strong_active_score')

def main():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text())
    cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
    cfg=cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(OUT/'common_gt'),TRACKERS_FOLDER=str(OUT/'MOT17/trackers'),TRACKERS_TO_EVAL=list(METHODS),
        BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
        SEQ_INFO={s:i['validation_frames'] for s,i in split.items()})
    dataset=cls(cfg);details=[];scenes=[];categories=Counter();gt_losses=Counter();geometry=[]
    for scene,info in split.items():
        records={}
        for method in METHODS:
            raw=dataset.get_raw_seq_data(method,scene);data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
            matches=[{} for _ in range(info['validation_frames'])]
            metrics[0].observe_match=lambda f,t,g,i,s:matches[f-1].__setitem__(g,t)
            result=metrics[0].eval_sequence(data)
            capacity=0
            for similarity in data['similarity_scores']:
                edges=similarity>=.5-np.finfo(float).eps
                if edges.size and edges.any():capacity+=int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(edges),perm_type='column')>=0))
            geometry.append(dict(sequence=scene,method=method,GT=data['num_gt_dets'],CLEAR_TP=int(result['CLR_TP']),CLEAR_FN=int(result['CLR_FN']),
                geometry_only_max_TP=capacity,geometry_only_min_FN=data['num_gt_dets']-capacity,
                note='Optimistic framewise maximum cardinality, ignores identity continuity; diagnostic reference, not replacement benchmark.'))
            records[method]=(raw,data,matches,result)
        old,olddata,om,ores=records[METHODS[0]];new,nd,nm,nres=records[METHODS[1]]
        gained=lost=0;history={};last_seen={}
        for frame in range(1,info['validation_frames']+1):
            assert (olddata['original_gt_ids'][frame-1]==nd['original_gt_ids'][frame-1]).all()
            oldmap={int(t):(tuple(b),float(s)) for t,b,s in zip(old['tracker_ids'][frame-1],old['tracker_dets'][frame-1],old['tracker_confidences'][frame-1],strict=True)}
            newmap={(tuple(b),float(s)):int(t) for t,b,s in zip(new['tracker_ids'][frame-1],new['tracker_dets'][frame-1],new['tracker_confidences'][frame-1],strict=True)}
            new_ids=set(map(int,new['tracker_ids'][frame-1]));kept=set(map(int,nd['original_tracker_ids'][frame-1]))
            gained+=len(set(nm[frame-1])-set(om[frame-1]))
            for gid in set(om[frame-1])-set(nm[frame-1]):
                lost+=1;gt_losses[scene,gid]+=1
                oldtid=om[frame-1][gid];key=oldmap[oldtid];score=key[1]
                exported=newmap.get(key);prior=history.get(gid)
                if exported is not None:
                    reason='same_box_exported_CLEAR_assignment_changed' if exported in kept else 'same_box_exported_but_preprocessed_out'
                elif score>=.60:reason='high_box_not_exported_confirmation_wait'
                elif prior is None:reason='low_box_no_previous_CLEAR_track'
                elif prior in new_ids:reason='low_box_previous_track_assigned_elsewhere'
                elif frame-last_seen[prior]-1>info['fps']:reason='low_box_previous_track_expired'
                elif last_seen[prior]<frame-1:reason='low_box_previous_track_lost_ineligible'
                else:reason='low_box_previous_track_active_but_not_selected'
                categories[reason]+=1
                details.append(dict(sequence=scene,validation_frame=frame,original_frame=info['first_original_frame']+frame-1,
                    gt_id=gid,old_matched_track=oldtid,old_matched_score=score,old_box_xywh=str(key[0]),
                    new_export_track=exported,new_previous_GT_track=prior,
                    new_box_matched_gt=next((g for g,t in nm[frame-1].items() if t==exported),None) if exported is not None else None,reason=reason))
            history.update(nm[frame-1]);last_seen.update({t:frame for t in new_ids})
        assert lost-gained==int(nres['CLR_FN'])-int(ores['CLR_FN'])
        scenes.append(dict(sequence=scene,recovered_GT_observations=gained,newly_missed_GT_observations=lost,net_FN_change=lost-gained))
        print(scene,'paired FN changes labelled',flush=True)
    assert sum(r['net_FN_change'] for r in scenes)==106
    c.c.write(OUT/'strong_active_newly_missed.csv',details)
    c.c.write(OUT/'strong_active_FN_changes.csv',scenes)
    c.c.write(OUT/'strong_active_FN_reason_counts.csv',[dict(reason=k,count=v) for k,v in categories.most_common()])
    c.c.write(OUT/'strong_active_GT_loss_counts.csv',[dict(sequence=s,gt_id=g,newly_missed_observations=n) for (s,g),n in gt_losses.most_common()])
    c.c.write(OUT/'strong_active_geometry_reference.csv',geometry)
    c.m.study.save_json(OUT/'strong_active_audit_notes.json',dict(scope='Offline comparison of matched GT observation sets on same inputs. Reason labels follow the old correctly matched box through new exports; descriptive, not unique causal attribution.',
        classification='Unexported high boxes start tentative tracks under unchanged code. Low-box statuses use previous CLEAR GT track and raw export history; no previous CLEAR track does not exclude an internal tentative track.',
        invariants='Same GT orders; every scene paired gain/loss difference equals actual FN change; combined net FN +106.',
        GT_never_enters_tracking=True,source_sha256=c.m.study.sha256(Path(__file__))))
    print('Gained',sum(r['recovered_GT_observations'] for r in scenes),'Lost',sum(r['newly_missed_GT_observations'] for r in scenes))
    print(categories)

if __name__=='__main__':main()
