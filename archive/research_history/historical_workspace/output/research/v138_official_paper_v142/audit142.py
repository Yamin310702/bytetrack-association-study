import common142 as c
import numpy as np,json,csv,gzip,collections
def stats(rows):
 e=np.array([r['EPE_px'] for r in rows]);n=np.array([r['EPE_WH'] for r in rows]);return dict(N=len(e),mean_EPE_px=float(e.mean()),median_EPE_px=float(np.median(e)),RMSE_2D_px=float(np.sqrt(np.mean(e*e))),p90_EPE_px=float(np.percentile(e,90)),mean_EPE_WH=float(n.mean()))
def bucket(g):return '0' if g==0 else '1' if g==1 else '2-4' if g<=4 else '5-10' if g<=10 else '>10'
def read(p):return list(csv.DictReader(open(p)))
def main():
 p=c.verify();done=json.loads((c.OUT/'forward_complete.json').read_text());assert c.sha(c.OUT/'preupdate_positions.jsonl.gz')==done['position_log_sha256']
 for r in done['files']:assert c.sha(r['path'])==r['sha256']
 owner=c.module('GTowner141',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;gg={};truth={};memo={}
 for inp in p['inputs']:
  seq=inp['scene'];a=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg[seq]={f:a[a[:,0]==f] for f in range(1,inp['frames']+1)}
  for r in a:
   if r[6]!=0 and r[7]==1:truth[seq,int(r[1]),int(r[0])]=r
 def own(s,f,b):
  key=s,f,tuple(b)
  if key not in memo:memo[key]=owner(b,gg[s][f])
  return memo[key]
 ex=collections.Counter();valid=[]
 with gzip.open(c.OUT/'preupdate_positions.jsonl.gz','rt') as h:
  for line in h:
   r=json.loads(line);m=r['method'];s=r['scene'];f=r['frame'];obs=r['observations'];ex[m,'raw_predictions']+=1;assert all(ff<f for ff,b in obs)
   if len(obs)!=2:ex[m,'fewer_than_two_observations']+=1;continue
   ids=[own(s,ff,b) for ff,b in obs]
   if ids[0] is None or ids[0]!=ids[1]:ex[m,'uncertain_or_changed_source_owner']+=1;continue
   if (s,ids[0],f) not in truth:ex[m,'current_valid_GT_absent']+=1;continue
   gt=truth[s,ids[0],f];ctr=gt[2:4]+gt[4:6]/2;delta=np.asarray(r['pred'])-ctr;gap=f-obs[-1][0]-1;valid.append(dict(method=m,scene=s,frame=f,GT=ids[0],track_id=r['track_id'],missing_gap=gap,gap_bucket=bucket(gap),motion_applied=r['motion_applied'],pred_x=r['pred'][0],pred_y=r['pred'][1],GT_x=float(ctr[0]),GT_y=float(ctr[1]),EPE_px=float(np.linalg.norm(delta)),EPE_WH=float(np.linalg.norm(delta/np.asarray(r['source_wh'])))));ex[m,'valid_clean_predictions']+=1
 methods=['V138_geometry','Official_ByteTrack'];summaries=[]
 def summarize(rows,scope):
  for method in methods:
   for scene in ['COMBINED_SEQ']+p['scenes']:
    sub=[r for r in rows if r['method']==method and (scene=='COMBINED_SEQ' or r['scene']==scene)]
    for b in ['all','0','1','2-4','5-10','>10']:
     rr=sub if b=='all' else [r for r in sub if r['gap_bucket']==b]
     if rr:summaries.append(dict(scope=scope,method=method,scene=scene,gap_bucket=b,**stats(rr)))
 summarize(valid,'conditional_clean_sources');ix={m:collections.defaultdict(list) for m in methods}
 for r in valid:ix[r['method']][r['scene'],r['GT'],r['frame'],r['missing_gap']].append(r)
 unique={m:{k:v[0] for k,v in z.items() if len(v)==1} for m,z in ix.items()};common=set.intersection(*[set(z) for z in unique.values()]);shared=[unique[m][k] for m in methods for k in sorted(common)];active={k for k in common if unique['V138_geometry'][k]['motion_applied']};summarize(shared,'common_exact_gap');summarize([unique[m][k] for m in methods for k in sorted(active)],'common_motion_active');c.write(c.OUT/'GT_position_errors.csv',valid);c.write(c.OUT/'GT_position_summary.csv',summaries);c.write(c.OUT/'common_positions.csv',shared);c.write(c.OUT/'position_exclusions.csv',[dict(method=m,reason=r,count=v) for (m,r),v in ex.items()]);c.save(c.OUT/'position_cohorts.json',dict(shared_GT_frame_gap_keys=len(common),shared_motion_active_keys=len(active),duplicate_keys_excluded={m:sum(len(v)>1 for v in d.values()) for m,d in ix.items()},V138_all_seeds_same_geometry=True,not_occlusion_length=True))
 tt=read(c.OUT/'timing_trace.csv');runtime=[]
 for m in p['methods']:
  for scene in ['COMBINED_SEQ']+p['scenes']:
   rows=[r for r in tt if r['method']==m and r['in_summary']=='True' and (scene=='COMBINED_SEQ' or r['scene']==scene)]
   if scene=='COMBINED_SEQ':assert len(rows)==2757
   for key in ['prep_ms','YOLO_ms','OSNet_ms','motion_ms','rawtracker_ms','context_relink_ms','tracking_only_ms','pipeline_component_sum_ms']:
    a=np.array([float(r[key]) for r in rows]);a=a[np.isfinite(a)];runtime.append(dict(method=m,scene=scene,component=key,N=len(a),mean_ms=float(a.mean()),median_ms=float(np.median(a)),p90_ms=float(np.percentile(a,90)),fps_from_mean=1000/float(a.mean()) if a.mean()>0 else None))
 estimates=[]
 for m in p['methods']:
  for scene in ['COMBINED_SEQ']+p['scenes']:
   rr=[r for r in runtime if r['method']==m and r['scene']==scene];lk={r['component']:r for r in rr};est=lk['prep_ms']['mean_ms']+lk['YOLO_ms']['mean_ms']+lk['tracking_only_ms']['mean_ms']+(lk['OSNet_ms']['mean_ms'] if m.startswith('V138') else 0.);estimates.append(dict(method=m,scene=scene,component_estimate_ms=est,sampled_OSNet_N=lk['OSNet_ms']['N'] if m.startswith('V138') else 0,not_sustained_pipeline_throughput=True))
 c.write(c.OUT/'pipeline_component_estimates.csv',estimates);c.write(c.OUT/'runtime_summary.csv',runtime);mm=read(c.OUT/'state_memory_trace.csv');memory=[];storage=json.loads((c.OUT/'model_storage.json').read_text());det=sum(storage['detector_only'][k] for k in ['parameter_bytes','buffer_bytes']);base=sum(storage[n][k] for n in ['shared','OSNet','ranker'] for k in ['parameter_bytes','buffer_bytes'])
 for m in p['methods']:
  rows=[r for r in mm if r['method']==m];peak=max(rows,key=lambda r:int(r['retained_bytes']));weights=det if m=='Official_ByteTrack' else base+max(sum(storage[f'{seq}_s{m.split("_s")[-1]}'][k] for k in ['parameter_bytes','buffer_bytes']) for seq in p['scenes']);memory.append(dict(method=m,sampled_peak_state_bytes=int(peak['retained_bytes']),sampled_peak_state_MiB=int(peak['retained_bytes'])/2**20,peak_scene=peak['scene'],peak_frame=int(peak['frame']),samples=len(rows),model_tensor_bytes=weights,model_tensor_MiB=weights/2**20,combined_retained_estimate_MiB=(weights+int(peak['retained_bytes']))/2**20,not_RSS_or_true_allocator_peak=True))
 c.write(c.OUT/'memory_summary.csv',memory);metrics=read(c.OUT/'tracking/full_train/metrics.csv');c.save(c.OUT/'analysis.json',dict(metrics=metrics,position=summaries,runtime=runtime,memory=memory,cohorts=json.loads((c.OUT/'position_cohorts.json').read_text())));print(json.dumps(dict(combined=[r for r in metrics if r['sequence']=='COMBINED_SEQ'],common_positions=[r for r in summaries if r['scope']=='common_exact_gap' and r['scene']=='COMBINED_SEQ' and r['gap_bucket']=='all'],memory=memory,runtime=[r for r in runtime if r['scene']=='COMBINED_SEQ' and r['component'] in ['tracking_only_ms','pipeline_component_sum_ms']]),indent=2))
if __name__=='__main__':main()
