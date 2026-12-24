"""Ordered exact CPU tensors despite deliberately reversed job completion."""
from common_bounded import *
from combined import CombinedAppearance as TwoWorkerAppearance
import threading
import unit_checks

class Spy(torch.nn.Module):
    def __init__(self):super().__init__();self.batches=[]
    def forward(self,x):
        self.batches.append(x.clone());return x.mean((1,2,3))[:,None].expand(-1,512)

class ReorderedCompletion(TwoWorkerAppearance):
    def __init__(self):self.finished=[];self.second_done=threading.Event();super().__init__()
    def prepare(self,image,item):
        index=item[0]
        if index==0:assert self.second_done.wait(timeout=10),'Second worker did not run.'
        result=super().prepare(image,item)
        if index>=0:self.finished.append(index)
        if index==1:self.second_done.set()
        return result

def main():
    unit_checks.main();pool=ReorderedCompletion()
    try:
        image=np.arange(40*40*3,dtype=np.uint8).reshape(40,40,3)
        boxes=np.array([[k%13,k%7,24+k%8,25+k%8,.9] for k in range(65)]+[[1,1,1,1,.1]],np.float32)
        a=Spy().eval();b=Spy().eval();device=torch.device('cpu')
        with torch.inference_mode():
            expected=base.appearance(a,image,boxes,device);actual=pool(b,image,boxes,device)
            assert pool.finished[0]==1,'Out-of-order test was not exercised.'
            assert np.array_equal(expected,actual) and exact_digest(a.batches)==exact_digest(b.batches)
            assert [len(x) for x in b.batches]==[64,1] and np.all(actual[-1]==0)
            assert all(x.is_inference() and x.dtype==torch.float32 and x.device.type=='cpu' for x in b.batches)
            assert pool(b,image,np.empty((0,5),np.float32),device).shape==(0,512)
        assert pool.metadata['workers']==2 and len(set(pool.metadata['worker_thread_ids']))==2
        assert pool.frame_lock.acquire(blocking=False)
        try:
            try:pool(b,image,boxes,device)
            except AssertionError as e:assert 'one input frame' in str(e)
            else:raise AssertionError('Concurrent frame call was not rejected.')
        finally:pool.frame_lock.release()
    finally:pool.close()
    assert pool.closed
    print('COMBINED CHECKS PASSED: original functions/tensors, forced out-of-order completion with ordered output,64+1 tail,invalid/empty crops,FP32 inference-mode CPU tensors,two actual threads,one-frame bound and clean shutdown.',flush=True)

if __name__=='__main__':main()
