"""Instrument the ORIGINAL bounded-V138 appearance path; no optimization.

CPU preprocessing uses perf_counter_ns. CUDA event intervals are resolved only
after the caller's existing synchronization, outside pipeline timers. No new
per-stage synchronization, pinning, async-copy, batch or precision changes.
"""
from common_bounded import *
import time,math

CPU_STAGES=['crop','rgb_resize','normalize_layout','stack','scatter']
GPU_STAGES=['H2D','forward','L2','D2H']

def assert_fp32(*modules):
    for m in modules:
        assert all(not p.requires_grad and p.dtype==torch.float32 for p in m.parameters()),'Frozen FP32 parameters required.'
        assert all(not b.is_floating_point() or b.dtype==torch.float32 for b in m.buffers())

def capture_stats(model):
    ts=tuple(model.features) if model.features is not None else ()
    seen=set();size=0
    for t in ts:
        s=t.untyped_storage();key=(str(t.device),s.data_ptr(),s.nbytes())
        if key not in seen:size+=s.nbytes();seen.add(key)
    return dict(detector_capture_tensors=len(ts),detector_capture_bytes=size)

class AppearanceProfiler:
    def __init__(self,device):
        self.device=torch.device(device);self.pending=False;self.pool={};self.frame=None
        if self.device.type=='cuda':
            # max_det=1000, unchanged batch64 => at most16 batches. Initialize
            # reusable CUDA events OUTSIDE frame timers, avoiding lazy init cost.
            for batch in range(16):
                for stage in GPU_STAGES:
                    pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                    for e in pair:e.record()
                    self.pool[batch,stage]=pair
            torch.cuda.synchronize(self.device)

    def api(self,stage,batch,fn):
        pair=self.pool.get((batch,stage))
        if pair:pair[0].record()
        t=time.perf_counter_ns();value=fn();wall=(time.perf_counter_ns()-t)/1e6
        if pair:pair[1].record()
        row=self.batches[batch];row[stage+'_host_api_ms']=wall
        self.frame[stage+'_host_api_ms']+=wall
        return value

    def __call__(self,model,image,boxes,device):
        assert not self.pending,'Resolve the preceding frame before reusing CUDA events.'
        assert torch.device(device)==self.device
        self.pending=True;self.batches=[]
        self.frame=dict(boxes=len(boxes),valid_crops=0,invalid_crops=0,batches=0)
        for stage in CPU_STAGES:self.frame[stage+'_cpu_wall_ms']=0.
        for stage in GPU_STAGES:self.frame[stage+'_host_api_ms']=0.
        result=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
        for k,a in enumerate(boxes):
            t=time.perf_counter_ns();crop=base.encoder.crop(image,a[:4]);self.frame['crop_cpu_wall_ms']+=(time.perf_counter_ns()-t)/1e6
            if crop is not None:
                valid.append(k)
                # Literal arithmetic from encoder.preprocess, split ONLY at
                # timing boundaries. Same cv2/PIL interpolation, float32 NumPy
                # operations, tensor layout and original per-crop order.
                t=time.perf_counter_ns()
                rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
                resized=base.encoder.Image.fromarray(rgb).resize((128,256),base.encoder.Image.Resampling.BILINEAR)
                self.frame['rgb_resize_cpu_wall_ms']+=(time.perf_counter_ns()-t)/1e6
                t=time.perf_counter_ns()
                array=np.asarray(resized,dtype=np.float32)/255.
                array=np.subtract(array,np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
                inputs.append(torch.from_numpy(np.ascontiguousarray(array.transpose(2,0,1))))
                self.frame['normalize_layout_cpu_wall_ms']+=(time.perf_counter_ns()-t)/1e6
                del rgb,resized,array
        self.frame['valid_crops']=len(inputs);self.frame['invalid_crops']=len(boxes)-len(inputs)
        for start in range(0,len(inputs),64):
            batch_index=start//64;size=min(64,len(inputs)-start);assert batch_index<16
            self.batches.append(dict(batch_index=batch_index,batch_size=size))
            t=time.perf_counter_ns();cpu_batch=torch.stack(inputs[start:start+64]);self.frame['stack_cpu_wall_ms']+=(time.perf_counter_ns()-t)/1e6
            batch=self.api('H2D',batch_index,lambda:cpu_batch.to(device));del cpu_batch
            embedding=self.api('forward',batch_index,lambda:model(batch))
            normalized=self.api('L2',batch_index,lambda:torch.nn.functional.normalize(embedding,dim=1));del embedding
            host=self.api('D2H',batch_index,lambda:normalized.cpu());del normalized
            t=time.perf_counter_ns();result[valid[start:start+64]]=host.numpy();self.frame['scatter_cpu_wall_ms']+=(time.perf_counter_ns()-t)/1e6
            del host
            # Keep `batch` until next assignment/function return, as original.
        self.frame['batches']=len(self.batches)
        return result

    def resolve(self):
        """Caller must finish its normal CUDA synchronization first."""
        assert self.pending
        for stage in GPU_STAGES:
            total=0.
            for row in self.batches:
                pair=self.pool.get((row['batch_index'],stage))
                if pair:
                    assert pair[1].query(),'Resolve after existing pipeline synchronization.'
                    value=pair[0].elapsed_time(pair[1]);assert value>=0
                else:value=float('nan')  # CPU QA is NOT a GPU timing result.
                row[stage+'_cuda_event_ms']=value;total+=value
            self.frame[stage+'_cuda_event_ms']=total if self.device.type=='cuda' else float('nan')
        self.frame['CPU_preprocess_wall_ms']=sum(self.frame[s+'_cpu_wall_ms'] for s in CPU_STAGES if s!='scatter')
        self.pending=False
        return dict(self.frame),[dict(r) for r in self.batches]
