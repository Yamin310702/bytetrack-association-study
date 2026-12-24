import bootstrap83 as c
import torch,numpy as np,json,csv,time
from types import SimpleNamespace

def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);ref=c.official();parent=c.b.c.verify();checks=[];timings=[];methods=[];layout={}
 for typ,arm in [('E4','frozen_motion'),('Joint','joint_motion')]:
  for e in parent['full_inputs']:
   seq=e['sequence'];info=e['info'];first=p['boundaries'][seq]+1;last=info['validation_frames'];cache=c.b.OUT/'cache'/arm/f'{seq}.npz';z=np.load(cache);args=SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False);ref.base.BaseTrack._count=0;t=ref.mod.BYTETracker(args,frame_rate=info['fps']);rows=[];assert t.max_time_lost==info['fps'];layout[seq]=dict(validation_frames=last-first+1,first_original_frame=first)
   for f in range(1,last+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi].copy();original=d.copy();ts=time.perf_counter_ns();tracks=t.update(d,[info['height'],info['width']],[info['height'],info['width']]);ms=(time.perf_counter_ns()-ts)/1e6;assert np.array_equal(original,d)
    if f>=first:
     timings.append(dict(scene=seq,model=typ,frame=f,tracks_before_export=len(tracks),detections=len(d),tracker_ms=ms))
     for tr in tracks:
      x,y,w,h=tr.tlwh;rows.append([f-first+1,tr.track_id,float(x),float(y),float(w),float(h),float(tr.score),-1,-1,-1])
   method=f'Official_{typ}_s{p["seed"]}';dest=c.OUT/'tracking/validation/MOT17/trackers'/method/'data'/f'{seq}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
   with dest.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),GT_runtime=False,cache_sha256=c.sha(cache)));methods.append(method);checks.append(dict(scene=seq,detector=typ,frames=last,measured=last-first+1,scale=1,effective_buffer=t.max_time_lost,source_revision=ref.env['byte_revision'],input_hash=c.sha(cache)));print('OFFICIAL',typ,seq,flush=True)
 c.write(c.OUT/'official_timing.csv',timings);c.save(c.OUT/'official_checks.json',checks);c.save(c.OUT/'official_methods.json',list(dict.fromkeys(methods)));c.save(c.OUT/'layout.json',layout);c.verify()
if __name__=='__main__':main()
