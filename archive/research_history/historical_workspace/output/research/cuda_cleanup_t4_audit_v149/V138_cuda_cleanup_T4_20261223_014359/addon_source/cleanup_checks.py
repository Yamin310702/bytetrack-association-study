"""Unit checks for unchanged preprocessing, invalid crops and 64+tail ordering."""
from common_bounded import *
from cleanup import appearance_cleanup
import unit_checks

class Spy(torch.nn.Module):
    def __init__(self):super().__init__();self.batches=[]
    def forward(self,x):
        self.batches.append(x.clone())
        return x.mean((1,2,3))[:,None].expand(-1,512)

def main():
    unit_checks.main()
    image=np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3)
    boxes=np.array([[0,0,24,30,.9]]*65+[[1,1,1,1,.1]],np.float32)
    a=Spy().eval();b=Spy().eval()
    with torch.inference_mode():
        x=base.appearance(a,image,boxes,torch.device('cpu'));y=appearance_cleanup(b,image,boxes,torch.device('cpu'))
        assert np.array_equal(x,y) and exact_digest(a.batches)==exact_digest(b.batches)
        assert [len(t) for t in a.batches]==[64,1] and np.all(x[-1]==0)
        assert appearance_cleanup(b,image,np.empty((0,5),np.float32),torch.device('cpu')).shape==(0,512)
    print('CLEANUP CHECKS PASSED: exact crop/input/output ordering, batch64+tail1, invalid crop and empty input; bounded-history checks unchanged.',flush=True)

if __name__=='__main__':main()
