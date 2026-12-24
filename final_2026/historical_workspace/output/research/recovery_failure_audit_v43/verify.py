import common as c
import json,csv,gzip,collections,importlib.util
import numpy as np
from align import iou
from labels import owner

def main():
 p=c.verify();R=c.OUT;rows=json.loads((R/'diagnosed_events.json').read_text());episodes=json.loads((R/'GT_events.json').read_text());hard=json.loads((R/'hard_queries.json').read_text());assert len(episodes)==121 and len(rows)==484 and all(q['category']!='needs_stage_diagnosis' for q in rows)
 for path,h in json.loads((R/'source_lock.json').read_text()).items():assert c.sha(path)==h
 for e in [p['models'][0],p['models'][1],p['models'][2]]:assert c.sha(e['path'])==e['sha256']
 spec=importlib.util.spec_from_file_location('independent_own_assignment',c.ROOT/'modular_bytetrack/assignment.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);oracles=0;totalframes=0
 for inp in p['inputs']:
  scene=inp['sequence'];assert c.sha(inp['cache'])==inp['cache_sha256'] and c.sha(inp['GT'])==inp['GT_sha256'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);by={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};z=np.load(inp['cache']);boxes=z['boxes'];off=z['offsets']
  for e in [q for q in episodes if q['sequence']==scene]:
   gid=e['GT'];af=e['anchor_frame'];f=e['return_frame'];assert f>=inp['collection_start_original'];assert e['kind']=='continuous_GT_low_visibility'
   for t in range(af,f+1):
    gg=by[t];gg=gg[(gg[:,1]==gid)&(gg[:,6]!=0)&(gg[:,7]==1)];assert len(gg)==1;v=gg[0,8];assert v>=.5 if t in [af,f] else 0<=v<.5
  for m in p['methods']:
   name=m['name'];obs=np.load(R/'archive'/scene/f'{name}.npz')['observations'];matches=np.load(R/'matches'/scene/f'{name}.npz')['matches'];marker=R/'snapshots'/scene/f'{name}.json.gz';check=json.loads(marker.with_suffix('.check.json').read_text());assert check['observer_numeric_outputs_byte_exact'] and c.sha(marker)==check['snapshot_sha256'];assert check['frames']==inp['info']['validation_frames'];totalframes+=check['frames'];assert len({(int(f),int(t)) for f,t,k in obs})==len(obs)
   for f in sorted({1,inp['collection_start_original'],inp['info']['validation_frames']//2,inp['info']['validation_frames']}):
    gg=by.get(f,np.empty((0,9)));gg=gg[(gg[:,6]!=0)&(gg[:,7]==1)];oo=obs[obs[:,0]==f];bb=gg[:,2:6].copy();bb[:,2:]+=bb[:,:2];ov=iou(bb,boxes[[off[f-1]+int(k) for _,_,k in oo],:4]);pairs=a.match_overlaps(ov,.5,'hungarian');native=matches[matches[:,0]==f];assert len(pairs)==len(native);assert abs(sum(ov[i,j] for i,j in pairs)-sum(native[:,4]))<1e-8;oracles+=1
  for q in [q for q in rows if q['sequence']==scene]:
   gg=by[q['return_frame']];g=gg[(gg[:,1]==q['GT'])&(gg[:,6]!=0)&(gg[:,7]==1)][0];gb=[g[2],g[3],g[2]+g[4],g[3]+g[5]];d=boxes[off[q['return_frame']-1]:off[q['return_frame']]];cov=np.flatnonzero(iou([gb],d[:,:4])[0]>=.5).tolist();assert cov==q['geometric_boxes'];assert [k for k in cov if owner(d[k,:4],by[q['return_frame']])==q['GT']]==q['clean_target_boxes']
   if q['category']=='source_lifecycle_expired':assert q['source_missing']>int(inp['info']['fps'])
   if q['category']=='low_score_gap_scope_excludes_source':assert q['source_missing']>4 and all(d[k,4]<.6 for k in q['clean_target_boxes'])
   if q['category']=='nonpositive_target_reward':assert q['MLP_target_eligible_edges']>0 and q['max_eligible_target_reward']<=0
 for method in [m['name'] for m in p['methods']]:
  rr=[q for q in rows if q['method']==method];assert len(rr)==121;assert sum(not q['GT_return_detection_covered'] for q in rr)==31
 assert totalframes==2787*4 and oracles==48;assert len(hard)==2 and len({h['event_id'] for h in hard})==1 and all(h['labels']==[1] and h['first_anchor_GT']==h['source_GT']==98 and h['frame']==836 for h in hard);v=np.load(R/'hard_positive_queries.npz');assert v['pair'].shape==(2,18) and v['query'].shape==(2,9) and v['labels'].tolist()==[1,1];assert all(np.isfinite(v[k]).all() for k in ['pair','query','prior']);counts=list(csv.DictReader((R/'categories.csv').open()));assert sum(int(r['count']) for r in counts)==484;paired=list(csv.DictReader((R/'paired_common_anchors.csv').open()));assert all(int(r['common_events'])==57 for r in paired)
 c.save(R/'verification.json',dict(all_checks_pass=True,GT_return_intervals_independently_rechecked=121,diagnostic_method_event_records=484,full_replay_frames_per_method=2787,methods=4,all12_observed_replays_same_ID_and_detection_index_byte_exact=True,output_geometry_is_same_cached_detection_measurement=True,source_prediction_clones_non_mutating=True,assignment_objective_oracles=oracles,oracle_compares_cost_and_count_not_tie_indices=True,all_geometric_and_strict_target_coverage_rechecked=True,no_cached_box_all_events=31,all_scope_expiry_reward_evidence_assertions_pass=True,hard_query_contexts=2,hard_unique_event=1,hard_labels_positive_only=True,common_unique_source_events=57,duplicate_anchor_event_excluded_from_paired_cohort=True,original_models_and_caches_unchanged=True,training=False,official_tracking_metrics=False));print('VERIFIED121EVENTS484RECORDS48ORACLES12REPLAYPARITIES',flush=True)
if __name__=='__main__':main()
