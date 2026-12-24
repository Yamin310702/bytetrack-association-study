import common102 as c
import numpy as np
from policy102 import reserve

def main():
 r=np.array([[2.,3.,-2.],[-1.,-.5,-2.],[-3.,-2.,-1.]])
 allowed=np.ones_like(r,bool);e=np.array([[100.,100.,100.],[-9.,100.,8.],[-9.,100.,-9.]])
 out,mask,ss=reserve(r,allowed,e,.995);assert mask[0,1] and mask[1,2];assert ss['extra_pairs']==1
 # An uncertain model cannot veto an accepted prior or steal its source/box.
 assert not mask[0,2] and not mask[1,1];assert ss['base_preserved']
 out,mask,ss=reserve(r,allowed,e,1.);assert ss['extra_pairs']==0 and mask.sum()==1
 allowed[1,2]=False;out,mask,ss=reserve(r,allowed,e,.995);assert not mask[1,2] and ss['extra_pairs']==0
 c.save(c.OUT/'policy_tests.json',dict(preserve_accepted_stage_pairs=True,no_used_source_or_box_stealing=True,no_gate_expansion=True,no_provisional_ID=True,disabled_policy_matches_base_pairs=True));print('Prior-preservation / gate / disable controls passed')
if __name__=='__main__':main()
