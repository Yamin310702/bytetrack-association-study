"""Frozen OSNet probe on current YOLOv8n boxes, no neural head training."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent
OUT=HERE/'results';SOURCE=PROJECT/'yolov8n_study/results';ENCODER=ROOT/'neural_recovery_reid';LOST=STUDY/'lost_case_expansion/results'
sys.path.insert(0,str(STUDY));sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'ambiguity_recovery'));sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2))
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('');return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in rows for k in q)));w.writeheader();w.writerows(rows)
def protocol():
 files=[HERE/n for n in ['common.py','extract.py','probe.py','probe_tracker.py']]+[ENCODER/'encoder.py',ENCODER/'vendor/osnet.py',STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py']
 return dict(scope='Stage1 frozen appearance separability probe, same7 MOT17 half-validation windows/2652frames; no new untouched test scenes.',
 encoder=json.loads((ENCODER/'results/encoder_provenance.json').read_text()),feature_cache='Fresh OSNet x0.25 embeddings for each current YOLOv8n cached detection row. Previous YOLOX feature row indices are never reused. Existing checkpoint only is reused.',
 query_cohort='All4357 F1 pre-matching lost states audited. Primary identity-labeled cohort913 from lost_case_expansion; source unique+history consistent+current sourceGT exists. No gallery quality filter in primary results; separately stratify contamination.',
 gallery='Birth initializes from raw crop; only high/confirmation observations score>=.60 update EMA normalize(.9*old+.1*new). Low-score/recovery never update. Also retain last-high descriptor. Use only frames strictly before query.',
 candidates='All current detections within normalized center distance<=2 from F1 predicted center (x/lastwidth,y/lastheight), width/height ratio in[.25,4]. Strict F1 gate marked separately; candidate generation uses no GT.',
 offline_labels='Candidate unique marked pedestrian GT IoU>=.5 => same sourceGT positive, other GT hard negative. Ignored GT overlap / ambiguous support / no GT support excluded from pair classification, retained in full-candidate ranking diagnostics. Never call no-GT candidate a known other person.',
 measures='Pair cosine distributions and rank-based AUROC(all pairs,secondary due dependence); per-query top1 on mixed positive+negative labeled candidate sets, IoU and last-high cosine controls; same-GT coverage before/after broad motion gate; per-scene and gap/visibility/gallery strata. Full-candidate top1 reports unknown winners. No IDSW improvement claim without whole-tracker testing.',
 labels_not_inputs=True,no_model_training=True,no_probability_calibration_claim=True,not_new_ReID_architecture=True,
 source_sha256={str(p):sha(p) for p in files})
def freeze():
 d=protocol();p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==d,'Frozen plan changed'
 else:save(p,d)
 return d
def verify():
 d=json.loads((OUT/'plan.json').read_text());assert d==protocol();return d
