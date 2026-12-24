"""Offline GT errors and runtime summaries. No tracking, training or tuning."""
import common93 as c
import numpy as np,json,csv,gzip,collections

def read(path):return list(csv.DictReader(path.open()))
def stats(rows):
 e=np.array([r['EPE_px'] for r in rows]);norm=np.array([r['EPE_WH'] for r in rows]);return dict(N=len(rows),mean_EPE_px=float(e.mean()),median_EPE_px=float(np.median(e)),XY_RMSE_px=float(np.sqrt(np.mean(e*e))),p90_EPE_px=float(np.percentile(e,90)),mean_EPE_WH=float(norm.mean()))
def bucket(g):return '0' if g==0 else '1' if g==1 else '2-4' if g<=4 else '5-10' if g<=10 else '>10'
def main():
 p=c.verify();owner=c.module('v93_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;gts={};truth={}
 for inp in c.inputs():
  s=inp['sequence'];a=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);a=a[a[:,0]<=p['prefix_end'][s]];gts[s]={f:a[a[:,0]==f] for f in range(1,p['prefix_end'][s]+1)}
  for r in a:
   if r[6]!=0 and r[7]==1:truth[s,int(r[1]),int(r[0])]=r
 memo={};ex=collections.Counter();valid=[];pairs=[]
 def own(s,f,b):
  key=(s,f,tuple(b))
  if key not in memo:memo[key]=owner(b,gts[s][f])
  return memo[key]
 with gzip.open(c.OUT/'preupdate_predictions.jsonl.gz','rt') as fh:
  for line in fh:
   r=json.loads(line);m=r['method'];s=r['scene'];f=r['frame'];ex[m,'raw_confirmed_predictions']+=1;obs=r['observations'];assert all(ff<f for ff,b in obs)
   if len(obs)!=2:ex[m,'fewer_than_two_observations']+=1;continue
   ids=[own(s,ff,b) for ff,b in obs]
   if ids[0] is None or ids[0]!=ids[1]:ex[m,'source_owner_uncertain_or_changed']+=1;continue
   key=s,ids[0],f
   if key not in truth:ex[m,'current_valid_GT_absent']+=1;continue
   gt=truth[key];centre=gt[2:4]+gt[4:6]/2;delta=np.asarray(r['pred'])-centre;gap=f-obs[-1][0]-1;row=dict(method=m,scene=s,frame=f,GT=ids[0],track_id=r['track_id'],last_seen=obs[-1][0],missing_gap=gap,gap_bucket=bucket(gap),visibility=float(gt[8]),pred_x=r['pred'][0],pred_y=r['pred'][1],GT_x=float(centre[0]),GT_y=float(centre[1]),err_x=float(delta[0]),err_y=float(delta[1]),EPE_px=float(np.linalg.norm(delta)),EPE_WH=float(np.linalg.norm(delta/np.array(r['source_wh']))),motion_applied=r.get('motion_applied',False));valid.append(row);ex[m,'valid_clean_predictions']+=1
   if r.get('motion_applied'):
    assert 1<=gap<=4
    for name in ['own_KF','official_KF_shadow','neural','V82_blend']:
     pred=np.asarray(r['pred'] if name=='V82_blend' else r[name]);dd=pred-centre;pairs.append(dict(scene=s,frame=f,GT=ids[0],track_id=r['track_id'],missing_gap=gap,gap_bucket=bucket(gap),visibility=float(gt[8]),predictor=name,pred_x=float(pred[0]),pred_y=float(pred[1]),GT_x=float(centre[0]),GT_y=float(centre[1]),EPE_px=float(np.linalg.norm(dd)),EPE_WH=float(np.linalg.norm(dd/np.array(r['source_wh'])))))
 summaries=[]
 def summarize(rr,scope,field='method'):
  group=collections.defaultdict(list)
  for r in rr:group[r[field]].append(r)
  for name,sub in group.items():
   summaries.append(dict(scope=scope,method=name,gap_bucket='all',**stats(sub)))
   for g in ['0','1','2-4','5-10','>10']:
    b=[r for r in sub if r['gap_bucket']==g]
    if b:summaries.append(dict(scope=scope,method=name,gap_bucket=g,**stats(b)))
 summarize(valid,'closed_loop_conditional')
 index={m:collections.defaultdict(list) for m in p['methods']}
 for r in valid:index[r['method']][r['scene'],r['GT'],r['frame'],r['missing_gap']].append(r)
 unique={m:{k:r[0] for k,r in ix.items() if len(r)==1} for m,ix in index.items()};common=set.intersection(*[set(x) for x in unique.values()]);cr=[unique[m][k] for m in p['methods'] for k in sorted(common)];summarize(cr,'four_method_common_exact_gap')
 active={k for k in common if unique['V82'][k]['motion_applied']};ar=[unique[m][k] for m in p['methods'] for k in sorted(active)];summarize(ar,'four_method_common_motion_active')
 summarize(pairs,'same_V82_observation_history','predictor')
 c.write(c.OUT/'GT_position_errors.csv',valid);c.write(c.OUT/'GT_position_summary.csv',summaries);c.write(c.OUT/'same_history_motion.csv',pairs);c.write(c.OUT/'four_method_common_positions.csv',cr);c.write(c.OUT/'position_exclusions.csv',[dict(method=m,reason=k,count=v) for (m,k),v in ex.items()]);c.save(c.OUT/'cohort_counts.json',dict(raw_records=sum(v for (m,k),v in ex.items() if k=='raw_confirmed_predictions'),valid_clean_predictions=len(valid),unique_clean_by_method={m:len(r) for m,r in unique.items()},duplicated_keys_excluded_by_method={m:sum(len(v)>1 for v in ix.values()) for m,ix in index.items()},four_method_common_exact_gap=len(common),four_method_common_motion_active=len(active),same_history_motion_queries=len(pairs)//4))
 tt=read(c.OUT/'timing_trace.csv');tim=[]
 for m in p['methods']:
  rr=[r for r in tt if r['method']==m];assert len(rr)==419
  for scope,sub in [('all419',rr),('motion_active',[r for r in rr if int(r['motion_queries'])>0])]:
   if not sub:continue
   for field in ['prep_ms','YOLO_P3_decode_ms','OSNet_ms','motion_ms','tracker_ms','component_sum_ms']:
    z=np.array([float(x[field]) for x in sub]);tim.append(dict(method=m,scope=scope,component=field,N=len(z),mean_ms=float(z.mean()),median_ms=float(np.median(z)),p90_ms=float(np.percentile(z,90))))
 c.write(c.OUT/'runtime_summary.csv',tim)
 metrics=read(c.OUT/'tracking/internal/metrics.csv');combined=read(c.OUT/'tracking/internal/combined_metrics.csv');old={r['sequence']:r for r in read(c.a.a.OUT/'tracking/internal/metrics.csv') if r['variant']=='V82'}
 for r in metrics:
  if r['variant']=='V82':
   for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(r[k])-float(old[r['sequence']][k]))<1e-9
 checks=json.loads((c.OUT/'replay_checks.json').read_text());assert len(checks)==3 and sum(x['prefix_frames'] for x in checks)==1393 and sum(x['OSNet_fresh_exact_frames'] for x in checks)==419 and all(x['V82_full_prefix_reference_exact'] and x['official_observer_exact_frames']==x['prefix_frames'] for x in checks);ident=read(c.OUT/'tracking/internal/independent_identity.csv');assert len(ident)==12 and all(x['independent_exact']=='True' for x in ident)
 c.save(c.OUT/'checks.json',dict(frozen_plan_verified=True,no_training_or_tuning=True,no_DanceTrack_inputs=True,GT_offline_only=True,positions_before_association_and_update=True,all_source_observations_strictly_in_past=True,all_fresh_YOLO_detections_exact_frames=1393,all_fresh_OSNet_exact_frames=419,official_traced_vs_uninstrumented_exact_frames=1393,full_prefix_V82_reference_exact_scenes=3,V82_internal_native_metrics_match=True,independent_IDTP_checks=12,all_internal_runtime_frames_per_method=419,shared_position_keys=len(common),shared_motion_active_keys=len(active),same_history_motion_queries=len(pairs)//4));c.save(c.OUT/'analysis.json',dict(combined_metrics=combined,position_summary=summaries,runtime_summary=tim,cohort_counts=json.loads((c.OUT/'cohort_counts.json').read_text()),note='Same-history motion comparison isolates predictor effect; closed-loop GT cohorts are survivor/clean-source conditional. Four-method shared cohort has identical GT/frame/missinggap but different observation histories. Cached appearance tracker-only time excludes detector and OSNet; component sum charges fresh OSNet only to appearance-using models. No paper benchmark reproduction or independent test claim.'))
 print('TRACKING',json.dumps(combined,indent=2));print('COHORTS',(c.OUT/'cohort_counts.json').read_text());c.verify()
if __name__=='__main__':main()
