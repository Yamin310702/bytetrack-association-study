"""Post-hoc probes of specific covariance changes linked to added identity errors."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT))
import all_scenes as study
spec=importlib.util.spec_from_file_location("recovery_noise_experiment",ROOT/"run.py")
noise=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=noise
spec.loader.exec_module(noise)

PROBES={
 "MOT17-02-FRCNN":{"unscaled_reference":None,"scaled_reference":[],
                  "skip_R_362":[362],"skip_R_420":[420],"skip_R_362_420":[362,420]},
 "MOT17-04-FRCNN":{"unscaled_reference":None,"scaled_reference":[],
                  "skip_R_18":[18],"skip_R_474":[474],"skip_R_477":[477],
                  "skip_R_474_477":[474,477],"skip_R_18_474_477":[18,474,477]},
}
LENGTHS={"MOT17-02-FRCNN":600,"MOT17-04-FRCNN":1050}
FPS=30


def main():
    (OUT/"probe_plan.json").write_text(json.dumps(dict(
        intervention="Use base R at the listed original frame(s); retain score-scaled R elsewhere.",
        probes=PROBES,scope="Mechanism diagnosis on observed scenes, with frame-specific interventions."),indent=2)+"\n")
    rows=[];events=[];checks={}
    dataset_class,metrics=study.evaluator_modules(study.EVALUATOR)
    for scene,probes in PROBES.items():
        with np.load(PROJECT/"all_scenes_results/cache"/f"{scene}.npz") as cache:
            boxes,offsets=cache["boxes"],cache["offsets"]
        for name,skip in probes.items():
            tracker=noise.noise_tracker(skip is not None,FPS)
            output=[]
            for frame,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
                for track in tracker.tracks:
                    track.score_scaling=skip is not None and frame not in skip
                obs=tracker.update([noise.original.Detection(d[:4],float(d[4])) for d in boxes[start:end]])
                for o in obs:
                    x,y,right,bottom=o.detection.xyxy
                    output.append([frame,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
            target=OUT/"trackers"/name/"data"/f"{scene}.txt"
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("w",newline="") as stream:csv.writer(stream).writerows(output)
            if name.endswith("reference"):
                reference="recover_gap1" if skip is None else "score_scaled_R"
                old=np.loadtxt(ROOT/"trackers"/reference/"data"/f"{scene}.txt",delimiter=",")
                checks[scene+"/"+name]=np.array_equal(np.asarray(output),old)
                assert checks[scene+"/"+name]
            elif skip:
                original=np.loadtxt(ROOT/"trackers/score_scaled_R/data"/f"{scene}.txt",delimiter=",")
                now=np.asarray(output)
                assert np.array_equal(now[now[:,0]<min(skip)],original[original[:,0]<min(skip)])
        cfg=dataset_class.get_default_dataset_config()
        cfg.update(GT_FOLDER=str(PROJECT/"all_scenes_results/gt"),TRACKERS_FOLDER=str(OUT/"trackers"),
                   TRACKERS_TO_EVAL=list(probes),BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,
                   DO_PREPROC=True,SEQ_INFO={scene:LENGTHS[scene]},PRINT_CONFIG=False)
        dataset=dataset_class(cfg)
        for name in probes:
            data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name,scene),"pedestrian")
            history={}
            def observe(frame,track,gt,iou,switched):
                old=history.get(gt)
                if switched:events.append(dict(scene=scene,variant=name,frame=frame,gt_id=gt,
                                               previous_track=old[1],new_track=track))
                history[gt]=(frame,track)
            metrics[0].observe_match=observe
            result={m.get_name():m.eval_sequence(data) for m in metrics}
            c,h,i=(result[k] for k in ("CLEAR","HOTA","Identity"))
            row=dict(scene=scene,variant=name,FP=int(c["CLR_FP"]),FN=int(c["CLR_FN"]),
                     IDSW=int(c["IDSW"]),Frag=int(c["Frag"]),IDF1=100*float(i["IDF1"]),
                     HOTA=100*float(np.mean(h["HOTA"])))
            rows.append(row);print(row,flush=True)
    study.write_rows(OUT/"probe_metrics.csv",rows)
    study.write_rows(OUT/"probe_id_switches.csv",events)
    (OUT/"probe_checks.json").write_text(json.dumps(dict(exact_reference_predictions=checks,
                   prefixes_unchanged_before_each_intervention=True),indent=2)+"\n")


if __name__=="__main__":
    main()
