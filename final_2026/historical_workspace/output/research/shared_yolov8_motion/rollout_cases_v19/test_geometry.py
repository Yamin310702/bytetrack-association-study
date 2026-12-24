import json,copy
from geometry_audit import annotate,OUT

def test():
    base=dict(descriptor=dict(source_box=[100,50,200,150],previous_boxes=[.1,.2,.2,.3]),prediction=[100,50,200,150],candidate_boxes=[[.1,.2,.2,.3]],candidate_indices=[9],minimum_IoU=.5,positive_indices=[],target_kind='no_match',outcome='unmatched_no_positive')
    c=annotate(copy.deepcopy(base));assert c['eligible_candidate_indices']==[9] and c['actionable_no_match']
    b=copy.deepcopy(base);b['candidate_boxes']=[[.6,.6,.7,.7]];c=annotate(b);assert c['nonempty_no_match'] and not c['actionable_no_match']
    b=copy.deepcopy(base);b.update(positive_indices=[9],target_kind='candidate',outcome='missed_positive');c=annotate(b);assert c['missed_positive_reason']=='global_assignment_competition'
    b['candidate_boxes']=[[.6,.6,.7,.7]];c=annotate(b);assert c['missed_positive_reason']=='IoU_gate_blocked'
    (OUT/'geometry_tests.json').write_text(json.dumps(dict(anisotropic_affine_geometry_checked=True,nonempty_not_automatically_actionable=True,gate_vs_assignment_split_checked=True),indent=2));print('GEOMETRY TESTS PASS')
if __name__=='__main__':test()
