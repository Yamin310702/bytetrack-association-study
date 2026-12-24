"""Offline diagnostic labels; never imported by decision or extraction code."""
import common as c
import numpy as np,json,csv,collections
def main():
 p=c.prepare();owner=c.module('v60_diagnostic_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 with (c.OUT/'tracking/validation_development_half/CLEAR_matches.csv').open() as h:matches=list(csv.DictReader(h))
 hit={}
 for r in matches:
  if r['variant'].startswith('control_s'):hit.setdefault((r['variant'],r['sequence'],int(r['frame'])),set()).add(int(r['gt_id']))
 matched_outputs={(r['variant'],r['sequence'],int(r['frame']),int(r['track_id'])):int(r['gt_id']) for r in matches}
 n=c.module('v60_audit_preprocessing',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=n.modules();cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(c.OUT/'tracking/validation_development_half/MOT17/trackers'),TRACKERS_TO_EVAL=[f'{a}_s{s}' for s in p['seeds'] for a in p['arms']],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={e['sequence']:e['info']['validation_frames'] for e in p['inputs'] if e['seed']==p['seeds'][0]});ds=cls(cfg);preprocessed={}
 rows=[];audit=json.loads((c.OUT/'weak_audits.json').read_text());labelled=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);first=e['info']['first_original_frame'];by={f:gt[gt[:,0]==first+f-1] for f in range(1,e['info']['validation_frames']+1)};cp=c.OUT/'cache'/f's{seed}'/f'{scene}.npz'
  with np.load(cp) as z:boxes=z['boxes'];offsets=z['offsets']
  stats=collections.Counter()
  for f,(a,b) in enumerate(zip(offsets[:-1],offsets[1:]),1):
   weak=boxes[a:b];weak=weak[weak[:,4]<.10];owners=[owner(d[:4],by[f]) for d in weak];known={o for o in owners if o is not None};stats['weak_boxes']+=len(weak);stats['weak_clean_owner_boxes']+=sum(o is not None for o in owners);stats['weak_clean_owner_person_frames']+=len(known);stats['baseline_missed_person_frames_with_clean_weak_box']+=len(known-hit.get((f'control_s{seed}',scene,f),set()))
  rows.append(dict(seed=seed,sequence=scene,**dict(stats)))
  for r in [r for r in audit if r['seed']==seed and r['sequence']==scene and r['assigned']]:
   recent=[owner(np.array(b),by[f]) for f,b in r['source_history']];gallery=owner(np.array(r['gallery_box']),by[r['gallery_frame']]);target=recent[0] if len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==gallery else None;incoming=owner(np.array(r['det_box']),by[r['frame']]);kind='source_uncertain' if target is None else 'candidate_uncertain' if incoming is None else 'locally_same_person' if incoming==target else 'locally_wrong_person';key=(r['variant'],scene,r['frame'],r['track_id'])
   data_key=(r['variant'],scene)
   if data_key not in preprocessed:preprocessed[data_key]=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(r['variant'],scene),'pedestrian')
   present=r['track_id'] in preprocessed[data_key]['original_tracker_ids'][r['frame']-1];status='evaluated_TP' if key in matched_outputs else 'evaluated_FP' if present else 'preprocessing_ignored';labelled.append(dict(seed=seed,sequence=scene,variant=r['variant'],frame=r['frame'],track_id=r['track_id'],source_GT=target,candidate_GT=incoming,label=kind,CLEAR_output_status=status,CLEAR_matched_GT=matched_outputs.get(key),det_score=r['det_score'],gap=r['gap'],IoU=r['IoU'],reward=r['reward'],row_margin=r['row_margin'],column_margin=r['column_margin']))
 c.write(c.OUT/'weak_support.csv',rows);c.write(c.OUT/'accepted_weak_labels.csv',labelled);counts={a:dict(collections.Counter(r['label'] for r in labelled if r['variant'].startswith(a+'_s'))) for a in p['arms'][1:]};outcounts={a:dict(collections.Counter(r['CLEAR_output_status'] for r in labelled if r['variant'].startswith(a+'_s'))) for a in p['arms'][1:]};c.save(c.OUT/'audit_summary.json',dict(support=rows,accepted_labels=counts,accepted_frame_output_status=outcounts,GT_used_only_after_tracking=True,ownership='ConservativeuniqueGTIoU/mixed-crop rule;unknownnotwrong. Localhistory+galleryagreementnotproofglobaloriginaltrackidentity. Countsrepeatseedsandpersonframes,notindependentpeople.',frame_status='NativeCLEAR matched outputTP/FPafterignorepreprocessing; a TP box doesnotprove correctoriginalidentity. Post-metric diagnostic only,notusedtotune rules.',weak_support='Clean-ownerweakpersonframesmissedbybaselineCLEAR. Conservativepotentialcohort,notallrecoverableFN,noraguaranteedcausalceiling.'));print(json.dumps(dict(owners=counts,current_frame_status=outcounts),indent=2));print('OFFLINE AUDIT COMPLETE')
if __name__=='__main__':main()
