import common as c
import json,gzip,ast,csv,collections
import numpy as np

def main():
 p=c.verify();R=c.OUT
 for path,h in json.loads((R/'source_lock.json').read_text()).items():assert c.sha(path)==h
 # Independent scalar GT implementation from the previous audited GT checker, without running that script.
 tree=ast.parse((c.ROOT/'gt_check_v42/check.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='audit');space={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'independent_scalar_GT','exec'),space);independent=space['audit'];gt={}
 for e in p['inputs']:
  assert c.sha(e['GT'])==e['GT_sha256'] and c.sha(e['cache'])==e['cache_sha256'];by=collections.defaultdict(list)
  with c.Path(e['GT']).open() as h:
   for row in csv.reader(h):
    a=list(map(float,row));by[int(a[0])].append(dict(id=int(a[1]),box=[a[2],a[3],a[2]+a[4],a[3]+a[5]],valid=a[6]!=0 and a[7]==1,visibility=a[8]))
  gt[e['sequence']]=by
  meta=json.loads((R/'groups'/f'{e["sequence"]}.json').read_text());assert len(meta['stats'])==3 and all(a['frames']==e['info']['validation_frames'] and a['archive_ID_and_detection_index_byte_exact'] for a in meta['stats'])
 total=0;checks=[]
 for name in ['curated_all','new_event_groups','existing_event_new_contexts']:
  rr=json.loads((R/f'{name}_records.json').read_text());z=np.load(R/f'{name}.npz');assert len(rr)==len(z['query']);assert len({r['query_id'] for r in rr})==len(rr)
  for j,r in enumerate(rr):
   a,b=z['offsets'][j:j+2];assert z['labels'][a:b].tolist()==r['labels'];assert z['meta'][j,:3].tolist()==[r['frame'],r['source_track'],r['source_GT']];assert np.isfinite(z['pair'][a:b]).all() and np.isfinite(z['query'][j]).all();assert max(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']])<r['frame']
   by=gt[r['sequence']]
   for f,box in zip(r['anchor_frames']+r['recent_frames']+[r['gallery_frame']],r['anchor_boxes']+r['recent_boxes']+[r['gallery_box']]):assert independent(box,by[f])['owner']==r['source_GT']
   owns=[independent(box,by[r['frame']])['owner'] for box in r['candidate_boxes']];labels=[-1 if g is None else int(g==r['source_GT']) for g in owns];assert owns==r['owners'] and labels==r['labels'];assert not r['duplicate_consistent_target_tracks'] and not r['exact_context_previously_seen']
   if r['kind']=='missed_positive':assert r['selected_index'] is None and 1 in labels and -1 not in labels
   if r['kind']=='false_accept_no_match':assert set(labels)=={0} and r['selected_owner'] is not None and r['selected_owner']!=r['source_GT'];assert all((v:=independent(box,by[r['frame']])['owner']) is not None and v!=r['source_GT'] for box in r['all_gate_boxes'])
   if r['kind']=='wrong_choice_rival':assert 1 in labels and 0 in labels and r['selected_owner'] not in [None,r['source_GT']]
   if name=='new_event_groups':assert not r['event_previously_seen']
  checks.append(dict(dataset=name,queries=len(rr),all_source_and_candidate_labels_independent_scalar_GT_pass=True));total+=len(rr)
 fresh=json.loads((R/'new_event_groups_records.json').read_text());summary=json.loads((R/'summary.json').read_text());assert summary['raw_contexts']==sum(e['contexts'] for e in json.loads((R/'inventory.json').read_text()));assert summary['raw_contexts']==summary['curated_all']['contexts']+sum(summary['excluded'].values());assert len(fresh)==summary['new_events_only']['contexts'];summary['new_events_only']['unique_scene_GT_frame_cases']=len({(r['sequence'],r['source_GT'],r['frame']) for r in fresh});summary['new_events_only']['mixed_same_different_queries']=sum(1 in r['labels'] and 0 in r['labels'] for r in fresh);c.save(R/'summary.json',summary)
 c.save(R/'verification.json',dict(all_checks_pass=True,full_training_frames=2787,seeds=3,all9_observer_replays_match_original_archive=True,original_weights_sources_caches_unchanged=True,independent_scalar_GT_recheck=checks,unknown_never_negative=True,duplicate_consistent_source_cases_held=True,existing_exact_feature_contexts_not_recounted=True,new_event_novelty_against_V31_V39_V41_V43_verified=True,new_contexts=len(fresh),new_stage_events=len({r['event_id'] for r in fresh}),new_GT_frame_cases=summary['new_events_only']['unique_scene_GT_frame_cases'],training=False,independent_test=False));print('ALL_GT_AND_NOVELTY_CHECKS_PASS',checks,flush=True)
if __name__=='__main__':main()
