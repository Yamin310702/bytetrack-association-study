import bootstrap83 as c
import torch,numpy as np,time,json,platform
from model82 import load
from kalman import KalmanFilter as OwnKF

def timing(fn):
 for _ in range(5):fn()
 rr=[]
 for _ in range(25):
  t=time.perf_counter_ns();fn();rr.append((time.perf_counter_ns()-t)/1e6)
 return dict(median_ms=float(np.median(rr)),p90_ms=float(np.percentile(rr,90)),repeats=25,warmups=5)
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);ref=c.official();kf=ref.loaded['kalman_filter'].KalmanFilter();m,_=load(p['checkpoint']);fixture=torch.load(c.OUT/'benchmark_fixture.pt',map_location='cpu',weights_only=False);bb=fixture['pixel_box'];w,h=np.maximum(bb[2:]-bb[:2],1.);obs=np.array([(bb[0]+bb[2])/2,(bb[1]+bb[3])/2,w/h,h]);mean,cov=kf.initiate(obs);rows=[]
 with torch.inference_mode():
  for n in [1,10,50,100]:
   ix=torch.arange(n)%len(fixture['boxes']);boxes=fixture['boxes'][ix];dt=fixture['dt'][ix];pastidx=fixture['indices'][ix];own=[OwnKF(bb) for _ in range(n)]
   def op():
    for i in range(n):kf.predict(mean,cov)
   def opu():
    for i in range(n):mm,cc=kf.predict(mean,cov);kf.update(mm,cc,obs)
   def cp():
    for q in own:q.predict()
   def cpu():
    for q in own:q.predict();q.update(bb)
   def neural():m.motion_from_p3(fixture['previous_p3'],fixture['current_p3'],boxes,dt,pastidx)
   for name,fn in [('official_KF_predict',op),('official_KF_predict_update',opu),('own_KF_predict',cp),('own_KF_predict_update',cpu),('motion_ROI_head',neural)]:rows.append(dict(queries=n,module=name,**timing(fn)))
 c.write(c.OUT/'module_benchmark.csv',rows);c.save(c.OUT/'benchmark_environment.json',dict(machine=platform.machine(),platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,threads=1,device='CPU',feature_shape=list(fixture['current_p3'].shape),scope='Module only: no image IO/CNN/OSNet/matching/GT. Head includes explicit ROI gather/grid_sample/norm/MLP. KF predict and predict+update reported separately.',memory_note='sample_regions uses feature[image_indices], gathering a full P3 map per query before grid_sample. Actual implementation adds O(K*C*H3*W3) time/temp memory, not ideal ROI-only O(K*C*9).',fixture_sha256=c.sha(c.OUT/'benchmark_fixture.pt')));c.verify()
if __name__=='__main__':main()
