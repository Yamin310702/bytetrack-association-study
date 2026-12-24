"""Read-only historical catalog. No training, settings search or protected-result selection."""
from pathlib import Path
import csv,json,hashlib,re,math
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';OUT.mkdir(exist_ok=True)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,x):Path(f).parent.mkdir(parents=True,exist_ok=True);Path(f).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(f,rows):
 if not rows:return
 with Path(f).open('w',newline='') as z:
  w=csv.DictWriter(z,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
paths=[Path(x) for x in Path('/private/tmp/v120_files.txt').read_text().splitlines()];paths=[x.resolve() for x in paths if 'cross_model_review_v120' not in str(x)];units={};protected={'dancetrack0016','dancetrack0020','dancetrack0008','dancetrack0012','dancetrack0015'};excluded_roots={'frozen_gate_holdout_v87','frozen_sequence_holdout_v67','v67_failure_audit_v68','independent_dancetrack_v32','independent_dancetrack_v34','independent_dancetrack_v35'};metrics=[];sources=[];skipped=[]
root=ROOT.resolve()
for f in paths:
 rel=f.relative_to(root);parts=rel.parts;unit='/'.join(parts[:2]) if parts[0] in ['shared_yolov8_motion','modular_bytetrack'] and len(parts)>2 else parts[0];u=units.setdefault(unit,dict(unit=unit,readme='',summary='',selection_files=[],selection_summaries=[],completion_files=[],numeric_result_files=0,protected_only_skipped=parts[0] in excluded_roots))
 if f.name=='README.md' and parts[0] not in excluded_roots:
  text=f.read_text(errors='replace');u['readme']=str(f);u['summary']=' '.join(text.splitlines()[:8])[:900]
 if f.name in ['selection.json','decision.json','selection_metadata.json','solution_decision.json'] and f.stat().st_size<2000000:
  try:
   d=json.loads(f.read_text());u['selection_files'].append(str(f));simple={k:v for k,v in d.items() if isinstance(v,(str,int,float,bool,type(None)))} if isinstance(d,dict) else {'type':'list'};u['selection_summaries'].append(simple)
  except (ValueError,AttributeError):pass
 if f.name.startswith('completion') and f.suffix=='.json':u['completion_files'].append(str(f))
 if f.suffix!='.csv' or f.stat().st_size>8000000:continue
 if parts[0] in excluded_roots:skipped.append(dict(path=str(f),reason='Protected-holdout family excluded from model recommendation'));continue
 if any(s in str(f).lower() for s in protected):skipped.append(dict(path=str(f),reason='Protected scene identifier in path'));continue
 if any(t in str(f).lower() for t in ['attempt','before_fix','metric_audit_before','initial_coarse_grid']):continue
 try:
  with f.open(newline='') as z:
   reader=csv.DictReader(z);header=reader.fieldnames or [];names={k.lower():k for k in header};required=['fn','idsw','idf1']
   if not all(k in names for k in required) or 'frame' in names or 'gt_id' in names:continue
   rows=list(reader)
 except (ValueError,UnicodeError,csv.Error):continue
 seqcol=next((names[k] for k in ['sequence','scene','seq'] if k in names),None)
 seqs={r.get(seqcol,'').lower() for r in rows} if seqcol else set()
 if seqs&protected:skipped.append(dict(path=str(f),reason='File contains protected scene; combined aggregate also excluded'));continue
 verified_seqs={x for x in seqs if x not in ['combined_seq','combined','all','total','overall','']}
 if not verified_seqs:
  sibling=f.parent/'metrics.csv'
  if sibling!=f and sibling.exists():
   try:
    other=list(csv.DictReader(sibling.open()));verified_seqs={str(r.get('sequence',r.get('scene',''))).lower() for r in other}-{ 'combined_seq','combined','all','total','overall',''}
   except (ValueError,UnicodeError,csv.Error):pass
 approved=lambda x:bool(re.match(r'^mot(?:17|20)-',x)) or x in ['dancetrack0001','dancetrack0002','dancetrack0006','dancetrack0023','dancetrack0024','dancetrack0027']
 known_noscene=str(rel) in ['shared_feature_joint_v82/results/comparison.csv','final_three_tracker_comparison_v113/results/comparison_summary.csv']
 benchmarkcol=names.get('benchmark');known_MOT=bool(benchmarkcol and rows and all(str(r.get(benchmarkcol,'')).upper() in ['MOT17','MOT20'] for r in rows))
 if verified_seqs and not all(approved(x) for x in verified_seqs):skipped.append(dict(path=str(f),reason='Sequence provenance outside approved training/reused-development cohorts'));continue
 if not verified_seqs and not known_noscene and not known_MOT:skipped.append(dict(path=str(f),reason='Aggregate sequence provenance unverified; catalog metadata only, not numerical model ranking'));continue
 u['numeric_result_files']+=1;sources.append(dict(path=str(f),sha256=sha(f),rows=len(rows),sequences=sorted(seqs),unit=unit))
 methodcol=next((names[k] for k in ['variant','method','arm','model','candidate','name','tracker'] if k in names),None)
 for i,r in enumerate(rows):
  seq=r.get(seqcol,'') if seqcol else '';combined=seq.lower() in ['combined_seq','combined','all','total','overall'] or not seqcol
  if not combined:continue
  try:vals={k:float(r[names[k]]) for k in required};assert all(math.isfinite(v) for v in vals.values())
  except (ValueError,TypeError,AssertionError):continue
  metrics.append(dict(unit=unit,source=str(f),row=i+2,sequence=seq or 'unspecified aggregate',method=r.get(methodcol,'') if methodcol else str(i),FN=vals['fn'],IDSW=vals['idsw'],IDF1=vals['idf1'],HOTA=r.get(names.get('hota',''),''),FP=r.get(names.get('fp',''),''),Frag=r.get(names.get('frag',''),''),cohort='File-local only; do not rank globally across detector/dataset/split differences'))
units=sorted(units.values(),key=lambda r:r['unit']);save(OUT/'experiment_catalog.json',units);write(OUT/'experiment_catalog.csv',[dict(unit=u['unit'],readme=u['readme'],summary=u['summary'],numeric_result_files=u['numeric_result_files'],selection_files=' | '.join(u['selection_files']),selection_summaries=json.dumps(u['selection_summaries'],ensure_ascii=False),completion_files=' | '.join(u['completion_files']),protected_only_skipped=u['protected_only_skipped']) for u in units]);write(OUT/'aggregate_results_catalog.csv',metrics);save(OUT/'metric_sources.json',sources);save(OUT/'excluded_sources.json',skipped);summary=dict(experiment_units=len(units),root_families=len({u['unit'].split('/')[0] for u in units}),readmes=sum(bool(u['readme']) for u in units),units_with_selection_records=sum(bool(u['selection_files']) for u in units),numeric_metric_files=len(sources),aggregate_rows=len(metrics),excluded_metric_files=len(skipped),no_new_protected_inference_or_tuning=True,no_global_cross_cohort_ranking=True,scope='Catalog includes audits/controls/ablation branches; units and rows are not independent trained models. Deep review and matched-cohort conclusions exported separately.');save(OUT/'inventory_summary.json',summary);print(json.dumps(summary,indent=2))
