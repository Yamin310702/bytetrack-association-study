"""Resolve prior-track status within saved FN reasons, without tracker interventions."""
from collections import Counter,defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('failure_status_context',HERE/'run.py')
d=importlib.util.module_from_spec(spec);sys.modules[spec.name]=d;spec.loader.exec_module(d)
c=d.c
NAMES=('fixed008','fixed010','fixed013')

def main():
    rows=[];combined=defaultdict(Counter);checks={}
    for benchmark,root,infos in c.m.datasets():
        cls,metrics=c.m.study.evaluator_modules(c.m.study.EVALUATOR)
        cfg=cls.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(root/'gt'),TRACKERS_FOLDER=str(c.OUT/benchmark/'trackers'),TRACKERS_TO_EVAL=list(NAMES),
            BENCHMARK=benchmark,SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,
            SEQ_INFO={i['name']:i['frames'] for i in infos})
        dataset=cls(cfg)
        for info in infos:
            scene=info['name']
            with np.load(d.OUT/'observation_codes'/(scene+'.npz')) as archive:
                saved={k:archive[k] for k in (*NAMES,'frame_gt')}
            for name in NAMES:
                raw=dataset.get_raw_seq_data(name,scene)
                data=dataset.get_preprocessed_seq_data(raw,'pedestrian')
                matches=[{} for _ in range(info['frames'])]
                metrics[0].observe_match=lambda f,t,g,i,s:matches[f-1].__setitem__(g,t)
                result=metrics[0].eval_sequence(data)
                history={};last_seen={};counts=Counter();pos=0
                for frame,gt_ids in enumerate(data['original_gt_ids'],1):
                    current={int(t):float(s) for t,s in zip(raw['tracker_ids'][frame-1],raw['tracker_confidences'][frame-1],strict=True)}
                    for gid in gt_ids:
                        gid=int(gid)
                        assert tuple(saved['frame_gt'][pos])==(frame,gid)
                        reason=d.REASONS[int(saved[name][pos])];pos+=1
                        if reason=='matched':continue
                        prior=history.get(gid)
                        if prior is None:status='never_CLEAR_matched_to_this_GT'
                        else:
                            assert prior in last_seen
                            if prior in current:
                                status='prior_track_exported_this_frame_high' if current[prior]>=.60 else 'prior_track_exported_this_frame_low'
                            elif frame-last_seen[prior]-1>info['fps']:status='prior_track_expired'
                            elif last_seen[prior]==frame-1:status='prior_track_active_but_unmatched'
                            else:status='prior_track_retained_but_lost'
                        counts[reason,status]+=1
                    history.update(matches[frame-1])
                    last_seen.update({tid:frame for tid in current})
                assert pos==len(saved[name]) and sum(counts.values())==int(result['CLR_FN'])
                for (reason,status),n in counts.items():
                    rows.append(dict(benchmark=benchmark,sequence=scene,variant=name,threshold=c.FLOORS[name],reason=reason,prior_track_status=status,count=n))
                    combined[benchmark,name][reason,status]+=n
                checks[f'{benchmark}/{scene}/{name}']=True
            print(benchmark,scene,'prior-track status cross-checks complete',flush=True)
    d.write('prior_track_status_by_reason.csv',rows)
    d.write('combined_prior_track_status.csv',[dict(benchmark=b,variant=v,threshold=c.FLOORS[v],reason=r,prior_track_status=s,count=n) for (b,v),counter in combined.items() for (r,s),n in counter.items()])
    c.m.study.save_json(d.OUT/'prior_track_checks.json',dict(all_33_scene_orders_and_fn_totals_match=checks,
        basis='Prior CLEAR GT association, raw exported track histories, exact configured retention rule; no GT enters tracker. Never CLEAR matched does not prove no internal tentative track existed.',
        source_sha256=c.m.study.sha256(Path(__file__))))

if __name__=='__main__':main()
