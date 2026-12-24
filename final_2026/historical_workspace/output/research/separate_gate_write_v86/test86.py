import common86 as a
import numpy as np,collections
from types import SimpleNamespace as NS
from tracker86 import Tracker
from tracker84 import Tracker as Original
from policies86 import gate_policy,keep_unoverlapped,guarded_observe
from memory84 import observe

def main():
 v=np.zeros((1,512),np.float32);v[0,0]=1;old=np.array([-10.,-25.,10.,25.]);pred={1:old.copy()};d=np.array([[30.,-25.,50.,25.,.8]]);q=NS(id=1,box=old,confirmed=True,last_seen=1,history=[(1,old.copy(),.9)],filter=NS(H=np.eye(4,8),P=np.eye(8),R=np.eye(4)));t=NS(frame=5,gallery={1:(v[0],v[0],1)});rec=[];stats=collections.Counter();gate=gate_policy(stats,rec);original=np.array([[False]]);ov=np.zeros((1,1))
 assert not gate(t,'high',[q],[0],d,v,pred,ov,original)[0,0]
 q.filter.P=np.eye(8)*1000;assert gate(t,'high',[q],[0],d,v,pred,ov,original)[0,0]
 q.filter.P=np.eye(8);shifted={1:old+np.array([40.,0.,40.,0.])};assert gate(t,'high',[q],[0],d,v,shifted,ov,original)[0,0]
 ortho=v.copy();ortho[0,0]=0;ortho[0,1]=1;assert not gate(t,'high',[q],[0],d,ortho,shifted,ov,original)[0,0]
 assert gate(t,'high',[q],[0],d,ortho,pred,ov,np.array([[True]]))[0,0]
 assert not gate(t,'low',[q],[0],d,v,shifted,ov,original)[0,0]
 q.last_seen=4;assert not gate(t,'high',[q],[0],d,v,shifted,ov,original)[0,0]
 # The write intervention must not change an already-computed same-frame match or KF update.
 x=Tracker(30,'IoU',max_low_gap=4);y=Tracker(30,'IoU',max_low_gap=4);z=Original(30,'IoU',max_low_gap=4)
 clean=np.array([[0.,0.,20.,50.,.9]]);r1=x.update(clean,v);assert r1==y.update(clean,v)==z.update(clean,v);observe(x,clean,v);observe(y,clean,v)
 overlap=np.array([[0.,0.,20.,50.,.9],[8.,0.,28.,50.,.9]]);v2=np.zeros((2,512),np.float32);v2[:,1]=1;y.appearance_write_policy=keep_unoverlapped;y.appearance_write_stats=collections.Counter();previous={k:(g.copy(),last.copy(),f) for k,(g,last,f) in y.gallery.items()}
 r2=x.update(overlap,v2);assert r2==y.update(overlap,v2)==z.update(overlap,v2);assert np.array_equal(x.tracks[0].filter.x,y.tracks[0].filter.x);assert np.array_equal(y.gallery[1][0],previous[1][0]);assert y.gallery[1][2]==previous[1][2];assert not np.array_equal(x.gallery[1][0],y.gallery[1][0]);observe(x,overlap,v2);guarded_observe(y,overlap,v2,observe);assert len(x.appearance_bank[1])==1 and not y.appearance_bank
 assert keep_unoverlapped(clean).tolist()==[True] # A single mixed crop is unobservable to this detection-overlap rule.
 result=dict(passed=True,uncertainty_changes_admission=True,uses_actual_motion_corrected_centre=True,orthogonal_appearance_rejected=True,never_removes_original_edges=True,active_low_stage_not_expanded=True,write_hold_keeps_full_gallery_tuple=True,same_frame_output_and_KF_unchanged_by_write_hold=True,sidecar_memory_uses_same_mask=True,unconfigured_copy_matches_original_fixture=True,single_detection_overlap_proxy_limitation_verified=True)
 a.save(a.OUT/'logic_tests.json',result);print(result)
if __name__=='__main__':main()
