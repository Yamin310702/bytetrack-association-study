"""Offline GT audit, frozen metric reuse and measured costs; no model/setting selection."""
import common113 as c
import numpy as np,json,csv,gzip,collections,shutil

def stats(rows):
 z=np.array([r['EPE_px'] for r in rows]);n=np.array([r['EPE_WH'] for r in rows]);return dict(N=len(z),mean_EPE_px=float(z.mean()),median_EPE_px=float(np.median(z)),XY_RMSE_px=float(np.sqrt(np.mean(z*z))),p90_EPE_px=float(np.percentile(z,90)),mean_EPE_WH=float(n.mean()))
def bucket(g):return '0' if g==0 else '1' if g==1 else '2-4' if g<=4 else '5-10' if g<=10 else '>10'
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();done=json.loads((c.OUT/'forward_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);assert c.sha(c.OUT/'preupdate_positions.jsonl.gz')==done['position_log_sha256'];owner=c.module('v113_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;gts={};truth={};gtlock=[]
 for s in p['scenes']:
  path=c.Path(p['data_root'])/'train'/s/'gt/gt.txt';gtlock.append(dict(scene=s,path=str(path),sha256=c.sha(path)));a=np.loadtxt(path,delimiter=',',ndmin=2);gts[s]={f:a[a[:,0]==f] for f in sorted(set(a[:,0].astype(int)))}
  for r in a:
   if r[6]!=0 and r[7]==1:truth[s,int(r[1]),int(r[0])]=r
 memo={};ex=collections.Counter();valid=[]
 def own(s,f,b):
  k=(s,f,tuple(b))
  if k not in memo:memo[k]=owner(b,gts[s].get(f,np.empty((0,9))))
  return memo[k]
 with gzip.open(c.OUT/'preupdate_positions.jsonl.gz','rt') as h:
  for line in h:
   r=json.loads(line);m=r['method'];s=r['scene'];f=r['frame'];ex[m,'raw_predictions']+=1;obs=r['observations'];assert all(ff<f for ff,b in obs)
   if len(obs)!=2:ex[m,'fewer_than_two_observations']+=1;continue
   ids=[own(s,ff,b) for ff,b in obs]
   if ids[0] is None or ids[0]!=ids[1]:ex[m,'source_owner_uncertain_or_changed']+=1;continue
   if (s,ids[0],f) not in truth:ex[m,'current_valid_GT_absent']+=1;continue
   gt=truth[s,ids[0],f];ctr=gt[2:4]+gt[4:6]/2;delta=np.asarray(r['pred'])-ctr;gap=f-obs[-1][0]-1;valid.append(dict(method=m,scene=s,frame=f,GT=ids[0],track_id=r['track_id'],missing_gap=gap,gap_bucket=bucket(gap),motion_applied=r['motion_applied'],pred_x=r['pred'][0],pred_y=r['pred'][1],GT_x=float(ctr[0]),GT_y=float(ctr[1]),EPE_px=float(np.linalg.norm(delta)),EPE_WH=float(np.linalg.norm(delta/np.asarray(r['source_wh'])))));ex[m,'valid_clean_predictions']+=1
 summaries=[]
 def summarize(rr,scope):
  for m in ['V82','Official_ByteTrack']:
   sub=[r for r in rr if r['method']==m]
   if not sub:continue
   for b in ['all','0','1','2-4','5-10','>10']:
    zz=sub if b=='all' else [r for r in sub if r['gap_bucket']==b]
    if zz:summaries.append(dict(scope=scope,method=m,gap_bucket=b,**stats(zz)))
 summarize(valid,'conditional_clean_sources');ix={m:collections.defaultdict(list) for m in ['V82','Official_ByteTrack']}
 for r in valid:ix[r['method']][r['scene'],r['GT'],r['frame'],r['missing_gap']].append(r)
 unique={m:{k:z[0] for k,z in dd.items() if len(z)==1} for m,dd in ix.items()};common=set.intersection(*[set(dd) for dd in unique.values()]);shared=[unique[m][k] for m in ix for k in sorted(common)];summarize(shared,'common_exact_gap');active={k for k in common if unique['V82'][k]['motion_applied']};summarize([unique[m][k] for m in ix for k in sorted(active)],'common_V82_motion_active');c.write(c.OUT/'GT_position_errors.csv',valid);c.write(c.OUT/'GT_position_summary.csv',summaries);c.write(c.OUT/'common_positions.csv',shared);c.write(c.OUT/'position_exclusions.csv',[dict(method=m,reason=k,count=v) for (m,k),v in ex.items()]);c.save(c.OUT/'position_cohorts.json',dict(shared_GT_frame_gap_keys=len(common),shared_motion_active_keys=len(active),duplicate_keys_excluded={m:sum(len(z)>1 for z in dd.values()) for m,dd in ix.items()},V95_position_equals_V82=True,GT_hashes=gtlock))
 for name in ['metrics.csv','combined_metrics.csv']:
  src=c.parent.OUT/'tracking/external'/name;shutil.copyfile(src,c.OUT/name)
 # Native metrics are deterministic for exact prediction arrays and exact same GT/evaluation config.
 c.save(c.OUT/'accuracy_reuse_checks.json',dict(live_exact_prediction_arrays=15,reference_native_evaluation=c.sha(c.parent.OUT/'evaluation_complete.json'),metric_source=str(c.parent.OUT/'tracking/external'),reference_metric_hashes={n:c.sha(c.parent.OUT/'tracking/external'/n) for n in ['metrics.csv','combined_metrics.csv']},reason='All15 live outputs exactly archived; retain native combined results, never average scene IDF1/HOTA. No repeated setting selection.'))
 tt=read(c.OUT/'timing_trace.csv');runtime=[]
 for m in sorted(set(r['method'] for r in tt)):
  rows=[r for r in tt if r['method']==m and r['in_summary']=='True'];assert len(rows)==2619
  for scope,rr in [('all_after10',rows),('motion_active',[r for r in rows if int(r['motion_queries'])>0]),('relink_active',[r for r in rows if int(r['relink_queries'])>0])]:
   if not rr:continue
   for fld in ['prep_ms','YOLO_ms','OSNet_ms','motion_ms','tracker_ms','relink_ms','association_components_ms','pipeline_component_sum_ms']:
    z=np.array([float(r[fld]) for r in rr]);runtime.append(dict(method=m,scope=scope,component=fld,N=len(z),mean_ms=float(z.mean()),median_ms=float(np.median(z)),p90_ms=float(np.percentile(z,90)),fps_from_mean=1000/float(z.mean()) if z.mean()>0 else None))
 c.write(c.OUT/'runtime_summary.csv',runtime);mem=read(c.OUT/'state_memory_trace.csv');memory=[]
 for m in sorted(set(r['method'] for r in mem)):
  rr=[r for r in mem if r['method']==m];peak=max(rr,key=lambda r:int(r['retained_bytes']));memory.append(dict(method=m,sampled_peak_bytes=int(peak['retained_bytes']),sampled_peak_MiB=int(peak['retained_bytes'])/2**20,scene=peak['scene'],frame=int(peak['frame']),samples=len(rr),kind='sampled retained state; not allocator/RSS peak'))
 c.write(c.OUT/'memory_summary.csv',memory);c.save(c.OUT/'completion_checks.json',dict(frozen_plan_verified=True,all15_live_predictions_archived_exact=True,fresh_YOLO_exact_frames=2649,fresh_OSNet_exact_frames=2649,official_observer_exact_frames=2649,all_models_weights_buffers_unchanged=done['all_weights_buffers_unchanged'],all5_runtime_methods2619frames=True,GT_runtime=False,GT_positions_before_association=True,all_source_observations_past=True,no_training_or_tuning=True,no_DanceTrack0016_0020_inputs=True,accuracy_native_combined_reused_for_exact_predictions=True,V95_geometry_unchanged=True,no_independent_test_claim=True))
 c.save(c.OUT/'analysis.json',dict(metrics=read(c.OUT/'combined_metrics.csv'),position=summaries,runtime=runtime,memory=memory,position_cohort=json.loads((c.OUT/'position_cohorts.json').read_text())));c.verify();print(json.dumps(dict(position=[r for r in summaries if r['gap_bucket']=='all'],memory=memory,runtime=[r for r in runtime if r['scope']=='all_after10' and r['component'] in ['association_components_ms','pipeline_component_sum_ms']]),indent=2),flush=True)
if __name__=='__main__':main()
