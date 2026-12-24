"""Exact preprocessing,64+tail,invalid/empty and profile accounting CPU tests."""
from common_bounded import *
from osnet_profile import AppearanceProfiler,CPU_STAGES,GPU_STAGES
import unit_checks

class Spy(torch.nn.Module):
    def __init__(self):super().__init__();self.batches=[]
    def forward(self,x):
        self.batches.append(x.clone())
        return x.mean((1,2,3))[:,None].expand(-1,512)

def main():
    unit_checks.main();device=torch.device('cpu');profile=AppearanceProfiler(device)
    image=np.arange(32*40*3,dtype=np.uint8).reshape(32,40,3)
    boxes=np.array([[0,0,24,30,.9]]*65+[[1,1,1,1,.1]],np.float32)
    a=Spy().eval();b=Spy().eval()
    with torch.inference_mode():
        expected=base.appearance(a,image,boxes,device);got=profile(b,image,boxes,device)
        assert np.array_equal(expected,got) and exact_digest(a.batches)==exact_digest(b.batches)
        assert [len(t) for t in a.batches]==[64,1] and np.all(got[-1]==0)
        frame,batches=profile.resolve();assert frame['valid_crops']==65 and frame['invalid_crops']==1
        assert [r['batch_size'] for r in batches]==[64,1]
        assert all(frame[s+'_cpu_wall_ms']>=0 for s in CPU_STAGES)
        assert all(np.isnan(frame[s+'_cuda_event_ms']) for s in GPU_STAGES)
        assert all(abs(sum(r[s+'_host_api_ms'] for r in batches)-frame[s+'_host_api_ms'])<1e-9 for s in GPU_STAGES)
        got=profile(b,image,np.empty((0,5),np.float32),device);assert got.shape==(0,512)
        frame,batches=profile.resolve();assert not batches and frame['batches']==frame['valid_crops']==0
    print('PROFILE CHECKS PASSED: original tensor values/batch order,64+1 tail,invalid/empty cases and CPU accounting. CUDA event values unavailable in this CPU unit test.',flush=True)

if __name__=='__main__':main()
