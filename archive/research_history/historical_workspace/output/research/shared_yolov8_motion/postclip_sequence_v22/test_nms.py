import infer as m
import numpy as np,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;prior=HERE.parent/'identity_origins_v21';sys.path.insert(0,str(prior));import local_clip_control as reference

def main():
    fixtures=0
    for scene in ['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']:
        for snap in json.loads((prior/'results'/scene/'inspection.json').read_text()):
            b=np.array(snap['boxes'],float);a=m.postclip(b);e=b[reference.nms(b)];m.exact(a,e);fixtures+=1
    for dtype in [np.float32,np.float64]:
        for n in [0,1]:
            b=np.zeros((n,5),dtype=dtype)
            if n:b[0]=[0,0,10,10,.9]
            m.exact(m.postclip(b),b)
    m.c.save(m.c.OUT/'nms_tests.json',dict(V21_real_frame_fixtures_exact=fixtures,empty_singleton_two_dtypes=True,original_retained_order_preserved=True));print('NMS REAL-FRAME PARITY PASS',fixtures)
if __name__=='__main__':main()
