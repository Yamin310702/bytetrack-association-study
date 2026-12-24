import common126 as c
import numpy as np
from link126 import offline_link
def traj(tid,frames,offset=0):return [[f,tid,f+offset-5,0,10,20,.9,-1,-1,-1] for f in frames]
def main():
 x=np.array(traj(1,[1,2,3])+traj(2,[5,6,7])+traj(3,[9,10,11]),float);out,links,st=offline_link(x,30,.25)
 assert len(links)==2 and len(set(out[:,1]))==1 and set(out[:,1])=={1}
 assert out[:,[0,2,3,4,5,6,7,8,9]].tobytes()==x[:,[0,2,3,4,5,6,7,8,9]].tobytes()
 # An equally plausible alternative source gives zero global margin.
 x=np.array(traj(1,[1,2,3])+traj(4,[1,2,3])+traj(2,[5,6,7]),float);out,links,st=offline_link(x,30,.25);assert not links
 x=np.array(traj(1,[1,2,3])+traj(2,[2,3,4]),float);out,links,st=offline_link(x,30,1.);assert not links
 x=np.array(traj(1,[1,2,3])+traj(2,[40,41,42]),float);out,links,st=offline_link(x,30,1.);assert not links
 x=np.array(traj(1,[1,2,3])+traj(2,[5,6,7],100),float);out,links,st=offline_link(x,30,.25);assert not links
 out,links,st=offline_link(x,30,None);assert out.tobytes()==x.tobytes() and not links
 x=np.array(traj(1,[1,2])+traj(2,[5,6]),float);out,links,st=offline_link(x,30,1.);assert not links
 r=dict(forward_chain_linked=True,global_competition_margin_rejects_ties=True,overlapping_intervals_not_merged=True,too_long_gap_rejected=True,far_geometry_rejected=True,short_tracklets_rejected=True,no_op_bit_exact=True,geometry_scores_order_preserved=True,no_duplicate_frame_IDs=True)
 c.save(c.OUT/'mechanism_tests.json',r);print(r)
if __name__=='__main__':main()
