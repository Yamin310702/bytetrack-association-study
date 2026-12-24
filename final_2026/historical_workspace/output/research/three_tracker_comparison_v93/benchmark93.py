import common93 as c
import torch,numpy as np,time
from model82 import load
from kalman import KalmanFilter as OwnKF

def timing(fn):
 for _ in range(5):fn()
 rr=[]
 for _ in range(25):
  t=time.perf_counter_ns();fn();rr.append((time.perf_counter_ns()-t)/1e6)
 return dict(median_ms=float(np.median(rr)),p90_ms=float(np.percentile(rr,90)),warmups=5,repeats=25)
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);ref=c.official();kf=ref.loaded['kalman_filter'].KalmanFilter();m,_=load(p['checkpoint']);f=torch.load(c.OUT/'benchmark_fixture.pt',map_location='cpu',weights_only=False);bb=f['pixel_box'];w,h=np.maximum(bb[2:]-bb[:2],1.);obs=np.array([(bb[0]+bb[2])/2,(bb[1]+bb[3])/2,w/h,h]);mean,cov=kf.initiate(obs);rows=[]
 with torch.inference_mode():
  for n in [1,10,50]:
   ix=torch.arange(n)%len(f['boxes']);boxes=f['boxes'][ix];dt=f['dt'][ix];idx=f['indices'][ix];own=[OwnKF(bb) for _ in range(n)]
   def op():
    for i in range(n):kf.predict(mean,cov)
   def ou():
    for i in range(n):mm,cc=kf.predict(mean,cov);kf.update(mm,cc,obs)
   def cp():
    for q in own:q.predict()
   def cu():
    for q in own:q.predict();q.update(bb)
   def neural():m.motion_from_p3(f['previous_p3'],f['current_p3'],boxes,dt,idx)
   for name,fn in [('official_KF_predict',op),('official_KF_predict_update',ou),('own_KF_predict',cp),('own_KF_predict_update',cu),('motion_ROI_MLP',neural)]:rows.append(dict(queries=n,module=name,**timing(fn)))
 c.write(c.OUT/'module_runtime.csv',rows);c.save(c.OUT/'module_benchmark_scope.json',dict(fixture_sha256=c.sha(c.OUT/'benchmark_fixture.pt'),scope='CPU1thread only these modules, no detector/encoder/matching/audit. KF official uses single-track API in this probe; real official tracker batch multi_predict separately timed in runtime_summary.',implementation_note='sample_regions materializes feature[indices] for each query; ROI head has extra O(Q*C*H3*W3) gather memory/time, not ideal O(Q*C*9). Constant8D KF O(T), dense pair cost O(TD), dense Hungarian worst-case O(max(T,D)^3). No formal end-to-end FLOP claim.'));c.verify()
if __name__=='__main__':main()
