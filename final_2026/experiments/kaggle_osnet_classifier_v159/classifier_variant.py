"""One inference-only change: discard OSNet's never-used eval classifier after load."""
from common_bounded import *

PAIR_ORDER=[['combined','no_classifier'],['no_classifier','combined'],['no_classifier','combined'],['combined','no_classifier']]

def method_name(arm,seed):
    assert arm in ['combined','no_classifier']
    return ('Combined_s' if arm=='combined' else 'NoClassifier_s')+str(seed)

def active_state_digest(enc):
    return exact_digest({k:v for k,v in enc.state_dict().items() if not k.startswith('classifier.')})

def build_encoder(arm,device):
    assert arm in ['combined','no_classifier']
    enc=base.encoder.build()  # original builder: exact checkpoint, strict load, CPU
    assert not enc.training and all(not m.training for m in enc.modules())
    assert all(p.device.type=='cpu' for p in enc.parameters())
    original={k:v for k,v in enc.state_dict().items() if k.startswith('classifier.')}
    assert set(original)=={'classifier.weight','classifier.bias'}
    removed_bytes=sum(v.numel()*v.element_size() for v in original.values())
    assert removed_bytes==8415252,'Unexpected classifier weights; do not silently change experiment.'
    active_hash=active_state_digest(enc)
    before=sum(p.numel()*p.element_size() for p in enc.parameters())
    if arm=='no_classifier':enc.classifier=torch.nn.Identity()  # eval returns before this module
    assert active_hash==active_state_digest(enc)
    after=sum(p.numel()*p.element_size() for p in enc.parameters())
    assert before-after==(removed_bytes if arm=='no_classifier' else 0)
    # Remove local checkpoint tensor references before GPU transfer; classifier
    # is never temporarily allocated on the candidate GPU or offloaded to CPU.
    del original
    enc=enc.to(device).eval().requires_grad_(False)
    info=dict(arm=arm,only_change='Remove unused eval classifier after strict CPU checkpoint load, before GPU transfer' if arm=='no_classifier' else 'Original Combined OSNet unchanged',
              active_state_SHA256=active_hash,original_classifier_bytes=removed_bytes,
              classifier_parameter_bytes=sum(p.numel()*p.element_size() for p in enc.classifier.parameters()),
              encoder_parameter_bytes_before=before,encoder_parameter_bytes_after=after,
              no_CPU_offload=True,all_eval=all(not m.training for m in enc.modules()))
    return enc,info

class EncoderTrace:
    """Reference only: preserve raw embeddings, batch input digests/order and norm output."""
    def __init__(self,enc,device):
        self.rows=[];self.max_batch=0;self.batch_calls=0;self.classifier_calls=0;self.pending=None;self.device=device
        self.handles=[enc.register_forward_pre_hook(self.before),enc.register_forward_hook(self.after),enc.classifier.register_forward_hook(self.classifier)]
    def before(self,module,args):
        x=args[0];assert x.dtype==torch.float32 and x.device==self.device and 1<=len(x)<=64
        self.pending=dict(shape=list(x.shape),input_SHA256=exact_digest(x));self.max_batch=max(self.max_batch,len(x));self.batch_calls+=1
    def after(self,module,args,value):
        assert isinstance(value,torch.Tensor) and value.dtype==torch.float32 and value.shape==(len(args[0]),512)
        self.rows.append(dict(self.pending,raw_embedding_SHA256=exact_digest(value)));self.pending=None
    def classifier(self,*args):
        self.classifier_calls+=1;raise AssertionError('OSNet eval unexpectedly executed classifier; abort.')
    def reset(self):self.rows=[];self.pending=None
    def close(self):
        for h in self.handles:h.remove()
