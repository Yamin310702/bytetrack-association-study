"""Locate changed CLEAR ID-switch events in scenes 02 and 04."""
import csv,json
from pathlib import Path
import sys
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
import all_scenes as study

ROOT=PROJECT/"recovery_noise_study"
OUT=Path(__file__).parent
SCENES={"MOT17-02-FRCNN":600,"MOT17-04-FRCNN":1050}
MODES=("recover_gap1","score_scaled_R")
dataset_class,metrics=study.evaluator_modules(study.EVALUATOR)
config=dataset_class.get_default_dataset_config()
config.update(GT_FOLDER=str(PROJECT/"all_scenes_results/gt"),TRACKERS_FOLDER=str(ROOT/"trackers"),
              TRACKERS_TO_EVAL=list(MODES),BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,
              DO_PREPROC=True,SEQ_INFO=SCENES,PRINT_CONFIG=False)
dataset=dataset_class(config)
with (ROOT/"metrics.csv").open() as stream:
 references={(r["sequence"],r["variant"]):r for r in csv.DictReader(stream)}
events=[];matched=[]
for scene in SCENES:
 for mode in MODES:
  data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(mode,scene),"pedestrian")
  history={};changes=[]
  def observe(frame,track,gt,iou,switched):
   prior=history.get(gt)
   if switched:
    changes.append(dict(scene=scene,variant=mode,frame=frame,gt_id=gt,
                        previous_frame=prior[0],previous_track_id=prior[1],new_track_id=track,
                        gt_iou=iou))
   history[gt]=(frame,track)
   matched.append(dict(scene=scene,variant=mode,frame=frame,gt_id=gt,track_id=track,
                       gt_iou=iou,id_switch=bool(switched)))
  metrics[0].observe_match=observe
  result=metrics[0].eval_sequence(data)
  assert len(changes)==int(references[scene,mode]["IDSW"])
  events.extend(changes)
study.write_rows(OUT/"all_id_switch_events.csv",events)
study.write_rows(OUT/"all_gt_matches.csv",matched)
differences=[]
for scene in SCENES:
 old={(r["frame"],r["gt_id"]):r for r in events if r["scene"]==scene and r["variant"]=="recover_gap1"}
 new={(r["frame"],r["gt_id"]):r for r in events if r["scene"]==scene and r["variant"]=="score_scaled_R"}
 for label,keys,source in (("added",new.keys()-old.keys(),new),("removed",old.keys()-new.keys(),old)):
  differences.extend(dict(change=label,**source[key]) for key in sorted(keys))
study.write_rows(OUT/"changed_id_switch_events.csv",differences)
print(json.dumps(differences,indent=2))
with (ROOT/"noise_events.csv").open() as stream:
 noise=list(csv.DictReader(stream))
for e in differences:
 if e["change"]!="added":continue
 tracks={int(e["previous_track_id"]),int(e["new_track_id"])}
 prior=[r for r in noise if r["variant"]=="score_scaled_R" and r["scene"]==e["scene"]
        and int(r["frame"])<=e["frame"] and int(r["track_id"]) in tracks]
 print("preceding recovery updates",e["scene"],e["frame"],e["gt_id"],prior)
