"""Real frozen OSNet CPU unit checks plus original Combined batching/order checks."""
from common_bounded import *
from classifier_variant import build_encoder,active_state_digest,EncoderTrace
import combined_checks

def main():
    combined_checks.main();device=setup('cpu')
    a,ai=build_encoder('combined',device);b,bi=build_encoder('no_classifier',device)
    assert ai['active_state_SHA256']==bi['active_state_SHA256'] and ai['classifier_parameter_bytes']==8415252 and bi['classifier_parameter_bytes']==0
    ta,tb=EncoderTrace(a,device),EncoderTrace(b,device)
    try:
        with torch.inference_mode():
            for size in [1,8]:
                x=torch.arange(size*3*256*128,dtype=torch.float32).reshape(size,3,256,128).remainder(251)/251
                ta.reset();tb.reset();y=a(x);z=b(x)
                assert torch.equal(y,z) and torch.equal(torch.nn.functional.normalize(y,dim=1),torch.nn.functional.normalize(z,dim=1))
                assert ta.rows==tb.rows
        assert ta.classifier_calls==tb.classifier_calls==0
    finally:ta.close();tb.close()
    print('CLASSIFIER CHECKS PASSED: strict checkpoint,active weights exact,8.0254MiB parameters removed,real raw/normalized OSNet outputs exact for batches1/8,classifier never executed; original 64+1/order checks passed.',flush=True)

if __name__=='__main__':main()
