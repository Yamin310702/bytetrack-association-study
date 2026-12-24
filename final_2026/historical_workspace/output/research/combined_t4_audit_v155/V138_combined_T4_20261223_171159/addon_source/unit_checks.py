"""Counter and retention edge cases; no learned model/data labels required."""
from common_bounded import *
from stream125 import Stream
from stream_bounded import BoundedStream
from features129 import Context
from bounded import BoundedContext

def main():
    a=Stream(30);b=BoundedStream(30);a.max_source_missed=b.max_source_missed=60;c=Context(30);d=BoundedContext(30)
    v=np.zeros((1,512),np.float32);v[0,0]=1.;boxes=np.array([[20,30,70,160,.9]],np.float32)
    for frame in range(1,121):
        boxes[0,0:4]=[20+frame*.1,30,70+frame*.1,160]
        boxes[0,4]=.9 if frame in [1,2,110,120] else .2
        event=[dict(frame=frame,track_id=1,det_index=0,stage='birth' if frame==1 else 'high' if boxes[0,4]>=.6 else 'low')]
        a.step(event,boxes,v);b.step(event,boxes,v);c.step(event,boxes,v);d.step(event,boxes,v)
        assert b.observation_counts[1]==len(a.hist[1])==frame
        assert np.log1p(b.observation_counts[1])==np.log1p(len(a.hist[1]))
        assert len(b.hist[1])==min(frame,2) and len(d.hist[1])==min(frame,12)
        assert exact_digest(a.gallery)==exact_digest(b.gallery)
        assert exact_digest(c.source(1,frame+1))==exact_digest(d.source(1,frame+1))
        assert exact_digest(c.gallery)==exact_digest(d.gallery)
        assert exact_digest(a.hist[1][-2:])==exact_digest(b.hist[1])
    assert len(a.hist[1])==120 and len(b.hist[1])==2
    print('UNIT CHECKS PASSED: counters, first observation, recent windows, sparse high updates, EMA and source features exact.')

if __name__=='__main__':main()
