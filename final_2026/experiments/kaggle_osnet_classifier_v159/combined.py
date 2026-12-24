"""Original two-worker CPU functions plus previously tested CUDA lifetimes."""
from common_bounded import *
from two_workers import TwoWorkerAppearance

PAIR_ORDER=[['bounded','combined'],['combined','bounded'],['combined','bounded'],['bounded','combined']]

class CombinedAppearance(TwoWorkerAppearance):
    def __init__(self):
        super().__init__();self.metadata['CUDA_cleanup']=True

    def __call__(self,model,image,boxes,device):
        assert not self.closed
        assert self.frame_lock.acquire(blocking=False),'Only one input frame may be in flight.'
        try:
            result=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
            # map yields in INPUT order even when jobs complete out of order.
            # At most one frame (original max_det1000) is submitted, no prefetch.
            for k,tensor in self.pool.map(lambda item:self.prepare(image,item),enumerate(boxes)):
                if tensor is not None:valid.append(k);inputs.append(tensor)
            # Literal original GPU batch/forward/normalization/copy expression.
            for start in range(0,len(inputs),64):
                batch=torch.stack(inputs[start:start+64]).to(device)
                result[valid[start:start+64]]=torch.nn.functional.normalize(model(batch),dim=1).cpu().numpy()
                del batch
            return result
        finally:self.frame_lock.release()

