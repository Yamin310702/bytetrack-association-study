"""Re-evaluate selected exports, verify all nested choices and recorded frame totals."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import common as a
from tracking_baseline import protocol,SETTINGS,OUT


def independently_evaluate_selected(folder,split):
 cls,metrics=a.c.m.study.evaluator_modules(a.c.m.study.EVALUATOR);cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(a.c.OUT/'common_gt'),TRACKERS_FOLDER=str(folder/'MOT17/trackers'),TRACKERS_TO_EVAL=['Appearance_inner_selected'],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s:q['validation_frames'] for s,q in split.items()});ds=cls(cfg);rr={m.get_name():{} for m in metrics}
 for scene in split:
  d=ds.get_preprocessed_seq_data(ds.get_raw_seq_data('Appearance_inner_selected',scene),'pedestrian');rr['CLEAR'][scene]=metrics[0].eval_sequence(d);rr['HOTA'][scene]=metrics[1].eval_sequence(d);rr['Identity'][scene]=a.c.c.evaluation.identity_evaluate(d)
 combined={m.get_name():m.combine_sequences(rr[m.get_name()]) for m in metrics};clear,hota,ident=[combined[n] for n in ['CLEAR','HOTA','Identity']]
 return dict(FP=int(clear['CLR_FP']),FN=int(clear['CLR_FN']),IDSW=int(clear['IDSW']),Frag=int(clear['Frag']),IDF1=100*float(ident['IDF1']),HOTA=100*float(np.mean(hota['HOTA'])))


def main():
 a.verify();assert json.loads((OUT/'plan.json').read_text())==protocol();split=json.loads((a.c.ARCHIVE/'split_info.json').read_text());folds=json.loads((a.STUDY/'residual_gru/results/plan.json').read_text())['folds']
 for folder,nsettings,expectedrows in [(OUT,9,26520),(a.OUT/'motion_control',6,18564)]:
  plan=json.loads((folder/'plan.json').read_text())
  for key in ['sources']:
   for path,digest in plan[key].items():assert a.sha(Path(path))==digest
  settings=plan['settings'];assert len(settings)==nsettings;choices=a.read(folder/'selected_settings.csv');sweep=a.read(folder/'inner_validation_sweep.csv');assert len(choices)==7 and len(sweep)==7*nsettings
  for q in choices:
   f=next(f for f in folds if f['test']==q['test_scene']);assert q['test_scene'] not in q['validation_scenes'].split(';') and q['validation_scenes'].split(';')==f['validation']
   candidates=[r for r in sweep if r['test_scene']==q['test_scene']]
   def priority(r):
    p=settings[r['setting']];return (float(r['IDF1']),float(r['HOTA']),-int(r['IDSW']),-len(p),-p.get('weight',0),-p.get('broad_floor',-1))
   best=max(candidates,key=priority);assert best['setting']==q['setting']
   source=folder/'MOT17/trackers'/q['setting']/'data'/(q['test_scene']+'.txt');target=folder/'MOT17/trackers/Appearance_inner_selected/data'/(q['test_scene']+'.txt');assert source.read_bytes()==target.read_bytes()
  metricrows=a.read(folder/'combined_metrics.csv');frames=a.read(folder/'frame_audit.csv');assert len(frames)==expectedrows
  for method in {r['variant'] for r in frames}:
   totals=Counter()
   for r in frames:
    if r['variant']==method:totals.update(FP=int(r['FP']),FN=int(r['FN']),IDSW=int(r['IDSW']))
   match=next(r for r in metricrows if r['variant']==method)
   for k in ['FP','FN','IDSW']:assert totals[k]==int(match[k])
   for scene,info in split.items():assert [int(r['frame']) for r in frames if r['variant']==method and r['sequence']==scene]==list(range(1,info['validation_frames']+1))
  for name in settings:
   for scene in split:
    path=folder/'MOT17/trackers'/name/'data'/(scene+'.txt');md=json.loads(path.with_suffix('.json').read_text());assert a.sha(path)==md['prediction_sha256'];assert a.sha(a.SOURCE/'cache'/(scene+'.npz'))==md['cache_sha256'];assert a.sha(a.OUT/'features'/(scene+'.npz'))==md['feature_sha256']
  fresh=independently_evaluate_selected(folder,split);recorded=next(r for r in metricrows if r['variant']=='Appearance_inner_selected')
  for k,v in fresh.items():assert abs(v-float(recorded[k]))<1e-8,(folder,k,v,recorded[k])
 a.save(OUT/'delivery_checks.json',dict(all9_primary_settings_and6_motion_control_settings_verified=True,all14_inner_only_setting_choices_recomputed=True,
  both_selected_export_sets_independently_reevaluated=True,all6_selected_metrics_match_fresh_evaluation=True,prediction_detection_feature_hashes_verified=True,
  all_45084_primary_and_control_model_frame_rows_verified=True,all_per_frame_FP_FN_IDSW_totals_match=True,all_source_hashes_unchanged=True,GT_not_used_in_runtime_tracker=True,pristine_holdout=False))
 print((OUT/'delivery_checks.json').read_text())


if __name__=='__main__':main()
