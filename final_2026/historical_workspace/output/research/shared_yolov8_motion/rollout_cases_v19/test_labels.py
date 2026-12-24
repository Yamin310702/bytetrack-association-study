import copy,json
import mine as m
import numpy as np

def test():
    gt=[]
    for f in [1,2,3]:
        gt.extend([[f,10,0,0,10,10,1,1,1],[f,20,20,0,10,10,1,1,1]])
    history=[dict(frame=f,box=np.array([0,0,10,10])) for f in [1,2]]
    descriptor=dict(label_history=history,elapsed=1,source_frame=2,source_box=np.array([0,0,10,10]),kf_center=np.array([5,5]))
    def run(boxes,choice):
        snap=dict(frame=3,boxes=boxes,transform=dict(sx=1,sy=1,left=0,top=0),stages=[dict(stage='high',minimum=.3,indices=list(range(len(boxes))),pairs=[] if choice is None else [(1,choice)],rows=[dict(track_id=1,descriptor=copy.deepcopy(descriptor),prediction=np.array([0,0,10,10]))])])
        cases,_=m.label_scene('toy',[snap],np.array(gt,float));return cases[0]
    a=run([[0,0,10,10,.8],[20,0,30,10,.8]],1);assert a['outcome']=='matched_wrong_person' and a['target_kind']=='candidate' and a['selected_GT']==20
    a=run([[20,0,30,10,.8]],0);assert a['target_kind']=='no_match' and a['actionable_no_match']
    a=run([[60,0,70,10,.8]],0);assert a['outcome']=='matched_background' and a['target_kind']=='no_match'
    a=run([[5,0,15,10,.8]],None);assert a['target_kind']=='audit_only_unknown'
    a=run([],None);assert a['target_kind']=='no_match' and not a['actionable_no_match']
    a=run([[0,0,10,10,.8]],None);assert a['outcome']=='missed_positive' and a['positive_in_all_detections']
    m.q.save(m.OUT/'label_tests.json',dict(wrong_person_owner_checked=True,absent_positive_is_stage_local_no_match=True,conservative_background_checked=True,unknown_not_negative=True,empty_pool_not_trainable_choice=True,missed_positive_checked=True))
    print('LABEL TESTS PASS')
if __name__=='__main__':test()
