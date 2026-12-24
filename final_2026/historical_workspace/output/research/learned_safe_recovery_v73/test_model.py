import common as c
import torch,numpy as np
from model import RecoveryMLP,choose
def main():
 m=RecoveryMLP(np.zeros(30),np.ones(30));rows=[dict(track_id=1,det_index=2,features=np.zeros(30,np.float32))];assert choose(m,rows)==[]
 with torch.no_grad():m.net[-1].bias.copy_(torch.tensor([3.,3.]))
 assert choose(m,rows,False)==[(1,2)] and choose(m,rows,True)==[]
 with torch.no_grad():m.net[-1].bias.copy_(torch.tensor([3.,-3.]))
 assert choose(m,rows,True)==[(1,2)]
 c.save(c.OUT/'model_tests.json',dict(epoch0_reject_all=True,learned_risk_veto=True,no_GT_or_ID_features=True,one_pair_maximum=True));print('MODEL TESTS PASSED')
if __name__=='__main__':main()
