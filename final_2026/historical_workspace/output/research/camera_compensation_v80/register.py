import boot as b
import cv2,numpy as np,json,argparse
from registration import prepare,estimate
def entries(phase):
 p=b.verify();out=[]
 if phase=='validation':
  for e in p['full_inputs']:
   for s in p['seeds']:
    ce=next(r for r in p['cached_E4'] if r['sequence']==e['sequence'] and r['seed']==s);out.append({**e,'seed':s,'cache':ce['path'],'cache_sha256':ce['sha256'],'measure_first':p['train_boundaries'][e['sequence']]+1})
 else:
  assert json.loads((b.OUT/'selection.json').read_text())['selected'] is not None
  out=[{**e,'measure_first':1} for e in p['inputs']]
 return out
def main(phase):
 b.time_check();cv2.setNumThreads(1);checks=[]
 for e in entries(phase):
  b.time_check();assert b.sha(e['cache'])==e['cache_sha256'];info=e['info'];root=b.Path(e['GT']).parents[1]/'img1'
  with np.load(e['cache']) as z:boxes=z['boxes'];offsets=z['offsets']
  rows=[];prev=None
  for f in range(1,info['validation_frames']+1):
   if f%100==0:b.time_check()
   original=info['first_original_frame']+f-1;im=cv2.imread(str(root/f'{original:06d}.jpg'));assert im is not None and im.shape[:2]==(info['height'],info['width']);lo,hi=offsets[f-1:f+1];current=prepare(im,boxes[lo:hi]);r=dict(valid=False,reason='first_frame',tracked=0,inliers=0,inlier_fraction=0.,dx=0.,dy=0.) if prev is None else estimate(prev,current);rows.append(dict(frame=f,original_frame=original,**r));prev=current
  path=b.OUT/'camera'/phase/f"s{e['seed']}"/f"{e['sequence']}.json";b.save(path,rows);checks.append(dict(seed=e['seed'],sequence=e['sequence'],frames=len(rows),valid=sum(r['valid'] for r in rows),sha256=b.sha(path),GT_used=False));print('REGISTERED',phase,checks[-1],flush=True)
 b.save(b.OUT/f'registration_checks_{phase}.json',checks);b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','comparison'],required=True);main(a.parse_args().phase)
