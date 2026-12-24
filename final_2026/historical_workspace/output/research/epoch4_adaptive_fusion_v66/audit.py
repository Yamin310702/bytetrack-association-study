import common as c
import json,csv,collections
def main():
 p=c.prepare();root=c.OUT/'tracking/validation_development_half'
 with (root/'CLEAR_matches.csv').open() as h:hits={(r['variant'],r['sequence'],int(r['frame']),int(r['track_id'])):r for r in csv.DictReader(h)}
 n=c.module('v66_native_preprocess',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=n.modules();valid={}
 for seed in p['seeds']:
  for arm in p['arms']:
   method=f'{arm}_s{seed}'
   for e in [e for e in p['inputs'] if e['seed']==seed]:
    scene=e['sequence'];cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(root/'MOT17/trackers'),TRACKERS_TO_EVAL=[method],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={scene:e['info']['validation_frames']});ds=cls(cfg);data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian')
    for frame,ids in enumerate(data['original_tracker_ids'],1):valid[(method,scene,frame)]=set(int(x) for x in ids)
 rows=json.loads((c.OUT/'recovery_snapshots.json').read_text())
 for r in rows:
  key=(r['variant'],r['sequence'],r['frame'],r['track_id']);hit=hits.get(key);r['native_status']='evaluated_TP' if hit is not None else 'evaluated_FP' if r['track_id'] in valid[key[:3]] else 'ignored';r['native_GT']=int(hit['gt_id']) if hit else None;r['native_IDSW']=hit['IDSW']=='True' if hit else False
 summary={}
 for arm in p['arms']:
  rr=[r for r in rows if r['variant'].startswith(arm+'_s')];summary[arm]=dict(accepted_gap_updates=len(rr),identity_labels=dict(collections.Counter(r['identity_label'] for r in rr)),native_status=dict(collections.Counter(r['native_status'] for r in rr)),current_frame_IDSW=sum(r['native_IDSW'] for r in rr),by_gap={gap:dict(events=len(gg),labels=dict(collections.Counter(r['identity_label'] for r in gg))) for gap in ['1–4','5–15','16+'] if (gg:=[r for r in rr if ('1–4' if r['gap']<=4 else '5–15' if r['gap']<=15 else '16+')==gap])})
 c.save(c.OUT/'recovery_audit.json',rows);c.save(c.OUT/'audit_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
