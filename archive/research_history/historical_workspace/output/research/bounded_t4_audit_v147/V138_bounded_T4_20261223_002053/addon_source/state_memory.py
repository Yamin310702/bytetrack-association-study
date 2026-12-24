"""Recursive online-state samples; models, input caches and logs are excluded."""
import sys,types,collections
import numpy as np
import torch
from bounded import online_state

def measure(own):
    seen=set();storages=set();cpu=0;cuda=0
    def visit(x):
        nonlocal cpu,cuda
        if id(x) in seen:return
        seen.add(id(x))
        if isinstance(x,(torch.nn.Module,types.FunctionType,types.MethodType,types.ModuleType,type)):return
        if isinstance(x,np.ndarray):
            cpu+=sys.getsizeof(x)
            if x.base is not None:visit(x.base)
            if x.dtype.hasobject:
                for v in x.flat:visit(v)
            return
        if isinstance(x,torch.Tensor):
            cpu+=sys.getsizeof(x);s=x.untyped_storage();key=(str(x.device),s.data_ptr(),s.nbytes())
            if key not in storages:
                storages.add(key)
                if x.device.type=='cuda':cuda+=s.nbytes()
                else:cpu+=s.nbytes()
            return
        cpu+=sys.getsizeof(x)
        if isinstance(x,dict):
            for k,v in x.items():visit(k);visit(v)
        elif isinstance(x,(list,tuple,set,frozenset,collections.deque)):
            for v in x:visit(v)
        elif hasattr(x,'__dict__'):visit(vars(x))
    visit(online_state(own))
    return dict(retained_CPU_bytes=cpu,retained_CUDA_bytes=cuda,retained_total_bytes=cpu+cuda)
