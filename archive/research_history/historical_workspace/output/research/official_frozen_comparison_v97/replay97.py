"""GT-free replay of pinned official tracker on exact cached V96 detections."""
import common97 as c
import numpy as np,torch,csv,json,configparser,shutil
from types import SimpleNamespace

def track(ref,boxes,offsets,fps,H,W):
 ref.base.BaseTrack._count=0;t=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps);assert t.max_time_lost==int(fps);rows=[]
 for f,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:]),1):
  d=boxes[lo:hi].copy();before=d.tobytes();tracks=t.update(d,[H,W],[H,W]);assert d.tobytes()==before
  for q in tracks:rows.append([f,int(q.track_id),*map(float,q.tlwh),float(q.score),-1,-1,-1])
 return rows

def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(protocol_sha256=c.sha(c.OUT/'plan.json'),GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);ref=c.module('v97_official',c.ROOT/'official_replay/run.py');assert ref.env['byte_revision']==p['official']['revision'];old=json.loads((c.ROOT/'three_tracker_comparison_v93/results/plan.json').read_text());sysmod=c.module('v97_common93',c.ROOT/'three_tracker_comparison_v93/common93.py');pre=[]
 # Known-data check of settings/input/export against all archived official outputs.
 for inp in sysmod.inputs():
  seq=inp['sequence'];N=old['prefix_end'][seq];end=old['train_end'][seq];spec=next(r for r in old['cache'] if r['scene']==seq)
  with np.load(spec['path']) as z:rr=track(ref,z['boxes'],z['offsets'][:N+1],inp['info']['fps'],inp['info']['height'],inp['info']['width'])
  got=np.asarray([[r[0]-end,*r[1:]] for r in rr if r[0]>end]);expected=np.loadtxt(c.ROOT/'three_tracker_comparison_v93/results/tracking/internal/MOT17/trackers/Official_ByteTrack/data'/f'{seq}.txt',delimiter=',',ndmin=2);assert got.shape==expected.shape and got.tobytes()==expected.tobytes();pre.append(dict(sequence=seq,official_reference_byte_exact=True))
 c.save(c.OUT/'preflight.json',pre);completed=[]
 for e in p['cache']:
  seq=e['sequence'];cfg=configparser.ConfigParser();cfg.read(c.parent.a.Path(p['data_root'])/'train'/seq/'seqinfo.ini');info=cfg['Sequence'];N=int(info['seqLength']);fps=int(info['frameRate']);H=int(info['imHeight']);W=int(info['imWidth'])
  with np.load(e['path']) as z:boxes=z['boxes'].copy();offsets=z['offsets'].copy()
  assert boxes.dtype==np.float32 and boxes.shape[1]==5 and len(offsets)==N+1 and offsets[-1]==len(boxes);rr=track(ref,boxes,offsets,fps,H,W);path=c.OUT/'tracking/external/MOT17/trackers/Official_ByteTrack/data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as f:csv.writer(f).writerows(rr)
  c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),cache_sha256=e['sha256'],GT_runtime=False,official_scale=1,official_effective_TTL=fps,official_revision=p['official']['revision']));files=[dict(path=str(path),sha256=c.sha(path))]
  for method in p['methods'][:-1]:
   source=c.parent.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';target=c.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);shutil.copyfile(source.with_suffix('.json'),target.with_suffix('.json'));assert c.sha(target)==c.sha(source);files.append(dict(path=str(target),sha256=c.sha(target)))
  completed.append(dict(sequence=seq,frames=N,files=files));print('OFFICIAL SAME YOLO',seq,N,'frames; output rows',len(rr),flush=True)
 shutil.copyfile(c.parent.OUT/'layout.json',c.OUT/'layout.json');c.save(c.OUT/'forward_complete.json',dict(selected=p['selected'],completed=completed,GT_runtime=False,same_exact_cached_detections=True,parent_predictions_byte_exact=True));c.verify()
if __name__=='__main__':main()
