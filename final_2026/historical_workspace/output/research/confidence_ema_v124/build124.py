"""Create isolated copies, changing only the existing-sample EMA line."""
from pathlib import Path
H=Path(__file__).resolve().parent
tracker=(H.parent/'appearance_memory_v84/tracker84.py').read_text();anchor="ema=.9*self.gallery[tid][0]+.1*value;ema/=np.linalg.norm(ema)"
assert tracker.count(anchor)==1
tracker='from ema124 import blend\n'+tracker.replace(anchor,"ema=blend(self.gallery[tid][0],value,self.ema_beta(event))")
(H/'tracker124.py').write_text('"""Original tracker stages/lifecycle preserved; isolated EMA-only change."""\n'+tracker)
stream=(H.parent/'frozen_validation_v96/features96.py').read_text();anchor="if old:ema=.9*old['ema']+.1*ema;ema/=np.linalg.norm(ema)"
assert stream.count(anchor)==1
stream='from ema124 import blend\n'+stream.replace(anchor,"if old:ema=blend(old['ema'],ema,self.ema_beta(ev))")
(H/'stream124.py').write_text('"""Original V95 query/history/high-reference rules; EMA-only change."""\n'+stream)
print('Generated isolated tracker124.py and stream124.py')
