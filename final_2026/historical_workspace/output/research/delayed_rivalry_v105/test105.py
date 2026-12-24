"""Online identity controls: delay, rivals, no future rewriting."""
import common105 as c
import torch,numpy as np
from pending105 import Decoder
class Fixed(torch.nn.Module):
 def forward(self,p,q):return p[:,:,0],torch.zeros(len(q))
def query(new,old,age,score):
 x=np.zeros((1,35),np.float32);x[0,0]=score
 return dict(new_ID=new,age=age,confirmation=10-age,pair=x,query=np.zeros(18,np.float32),candidates=[dict(old_ID=old,allowed=True)],prior_published_observations=age)
def main():
 d=Decoder(Fixed(),0,1);raw=np.array([[10,21,0,0,10,10,.8]])
 first,cc=d.apply(10,raw,[query(21,14,0,4)]);assert not cc and not d.aliases and first[0,1]==21
 later,cc=d.apply(11,raw,[query(21,14,1,4)]);assert cc==[21] and later[0,1]==14 and first[0,1]==21
 d=Decoder(Fixed(),0,1);raw=np.array([[10,21,0,0,10,10,.8],[10,22,20,0,30,10,.8]])
 out,cc=d.apply(10,raw,[query(21,14,1,2),query(22,14,0,5)]);assert not cc and not d.aliases
 out,cc=d.apply(11,raw,[query(21,14,2,2),query(22,14,1,5)]);assert cc==[22] and d.aliases=={22:14} and len(set(out[:,1]))==2
 out,cc=d.apply(12,np.array([[12,23,0,0,10,10,.8]]),[query(23,14,2,100)]);assert not cc and out[0,1]==23
 d=Decoder(Fixed(),0,1);out,cc=d.apply(10,raw,[query(21,14,1,-1)]);assert not cc and np.array_equal(out,raw)
 c.save(c.OUT/'policy_tests.json',dict(minimum_delay=True,immature_winner_no_reservation=True,global_source_competition=True,no_past_ID_rewrite=True,no_alias_chain=True,no_match_boxes_preserved=True))
 print('Delay / no reservation / rivalry / no past rewrite / collision-safe IDs / no-match box controls passed')
if __name__=='__main__':main()
