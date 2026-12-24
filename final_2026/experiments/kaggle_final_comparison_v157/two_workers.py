"""Original CPU crop/preprocess functions in two threads, in detection order."""
from common_bounded import *
from concurrent.futures import ThreadPoolExecutor
import threading,time,resource

def assert_fp32(*modules):
    for m in modules:
        assert all(not p.requires_grad and p.dtype==torch.float32 for p in m.parameters())
        assert all(not b.is_floating_point() or b.dtype==torch.float32 for b in m.buffers())

def capture_stats(model):
    ts=tuple(model.features) if model.features is not None else ();seen=set();size=0
    for t in ts:
        s=t.untyped_storage();key=(str(t.device),s.data_ptr(),s.nbytes())
        if key not in seen:size+=s.nbytes();seen.add(key)
    return dict(detector_capture_tensors=len(ts),detector_capture_bytes=size)

def host_info():
    info=dict(CPU_logical_count=os.cpu_count(),Torch_threads=torch.get_num_threads(),OpenCV_threads=cv2.getNumThreads(),BLAS_env={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']})
    if hasattr(os,'sched_getaffinity'):info['CPU_affinity']=sorted(os.sched_getaffinity(0))
    for path in ['/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/cpu/cpu.cfs_quota_us','/sys/fs/cgroup/cpu/cpu.cfs_period_us']:
        p=Path(path)
        if p.is_file():info[path]=p.read_text().strip()
    return info

def rss_highwater_bytes():
    # Unix process-lifetime high-water mark, INCLUDING startup and warmup.
    x=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(x if sys.platform=='darwin' else x*1024)

class TwoWorkerAppearance:
    def __init__(self):
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='v138-prep')
        self.frame_lock=threading.Lock();self.closed=False
        start=time.perf_counter_ns();barrier=threading.Barrier(3)
        image=np.zeros((32,32,3),np.uint8);box=np.array([0,0,32,32,.9],np.float32)
        def warm(index):
            barrier.wait(timeout=30)
            self.prepare(image,(index,box))
            return threading.get_ident()
        jobs=[self.pool.submit(warm,-1),self.pool.submit(warm,-2)]
        try:
            barrier.wait(timeout=30);ids=[f.result() for f in jobs]
            assert len(set(ids))==2,'Two distinct worker threads required.'
        except BaseException:
            self.close();raise
        self.metadata=dict(workers=2,worker_thread_ids=ids,max_frames_in_flight=1,initialization_warmup_ms=(time.perf_counter_ns()-start)/1e6,functions='Original encoder.crop and encoder.preprocess, unchanged',inference_mode_in_workers=True,**host_info())

    def prepare(self,image,item):
        index,a=item
        # Inference mode is thread-local; match the original main-thread mode.
        # Only CPU functions run here. Neural inference stays on the main thread.
        with torch.inference_mode():
            crop=base.encoder.crop(image,a[:4])
            return index,None if crop is None else base.encoder.preprocess(crop)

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
            return result
        finally:self.frame_lock.release()

    def close(self):
        if not self.closed:
            self.closed=True;self.pool.shutdown(wait=True,cancel_futures=True)
