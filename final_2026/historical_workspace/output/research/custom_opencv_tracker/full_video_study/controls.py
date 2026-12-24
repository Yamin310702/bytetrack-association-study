"""Run a high-only ablation and a single-frame diagnostic counterfactual."""
from pathlib import Path
import csv,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tracker import Tracker,Detection
sys.path.insert(0,str(HERE.parents[1]/"stage2_score_experiment"))
from run import evaluator_modules,write_rows
SCENE="MOT17-02-FRCNN"
with np.load(HERE/"detections.npz") as a:
 boxes,offsets=a["boxes"],a["offsets"]
variants=("high-only","adaptive_frame139_diagnostic")
for mode in variants:
 tracker=Tracker("high-only" if mode=="high-only" else "adaptive",buffer=30)
 normal_floor=tracker.score_floor
 if mode!="high-only":
  tracker.score_floor=lambda track: .10 if tracker.frame==139 else normal_floor(track)
 rows=[]
 for f,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
  obs=tracker.update([Detection(d[:4],float(d[4])) for d in boxes[start:end]])
  for o in obs:
   x,y,right,bottom=o.detection.xyxy*2
   rows.append([f,o.track_id,x,y,right-x,bottom-y,o.detection.score,-1,-1,-1])
 path=HERE/"trackers"/mode/"data"/f"{SCENE}.txt"
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("w",newline="") as stream:csv.writer(stream).writerows(rows)
dataset_class,metrics=evaluator_modules(HERE/"vendor")
cfg=dataset_class.get_default_dataset_config()
cfg.update(GT_FOLDER=str(HERE/"gt"),TRACKERS_FOLDER=str(HERE/"trackers"),TRACKERS_TO_EVAL=list(variants),
           BENCHMARK="MOT17",SPLIT_TO_EVAL="train",SKIP_SPLIT_FOL=True,DO_PREPROC=True,SEQ_INFO={SCENE:600},PRINT_CONFIG=False)
dataset=dataset_class(cfg)
summaries=[];counterfactual={}
for mode in variants:
 data=dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(mode,SCENE),"pedestrian")
 matches={}
 metrics[0].observe_match=lambda f,t,g,i,s:matches.update({(f,g):t})
 results={m.get_name():m.eval_sequence(data) for m in metrics}
 c,i,h=(results[k] for k in ("CLEAR","Identity","HOTA"))
 row=dict(mode=mode,FP=int(c["CLR_FP"]),FN=int(c["CLR_FN"]),IDSW=int(c["IDSW"]),
          IDF1=100*float(i["IDF1"]),HOTA=100*float(np.mean(h["HOTA"])))
 summaries.append(row)
 if mode!="high-only":
  counterfactual=dict(frame_139_G17_track=matches.get((139,17)),frame_145_G17_track=matches.get((145,17)),
                      changed_rule="Use floor 0.10 only at original frame 139; all other frames use adaptive rule.",
                      purpose="Post-hoc mechanism diagnosis on observed data.")
write_rows(HERE/"analysis/control_metrics.csv",summaries)
(HERE/"analysis/frame139_counterfactual.json").write_text(json.dumps(counterfactual,indent=2)+"\n")
print(json.dumps(dict(controls=summaries,counterfactual=counterfactual),indent=2))
