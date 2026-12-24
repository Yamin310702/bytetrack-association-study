"""Offline descriptive classification. This module is never imported by tracking code."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a,b):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
 inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(2)
 union=np.maximum(a[:,2:]-a[:,:2],0).prod(1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(1)[None,:]-inter
 return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def align(gt_boxes,out_boxes):
 ov=iou(gt_boxes,out_boxes);nr,nc=ov.shape
 if not nr or not nc:return {}
 allow=ov>=.5;cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allow,-(min(nr,nc)+1+ov),0.)
 ii,jj=linear_sum_assignment(cost)
 return {int(i):int(j) for i,j in zip(ii,jj) if j<nc and allow[i,j]}
def gap_bucket(g):
 if g is None:return 'no_source'
 return '0' if g==0 else '1' if g==1 else '2-4' if g<=4 else '5-14' if g<=14 else '15-30' if g<=30 else '31+'
def eligible(score,g,confirmed=True,live=True):
 if not confirmed or not live:return False
 return score>=.6 or (.1<=score<.6 and 0<=g<=4)
def classify(q):
 if q['correct_source_output']:return 'correct_source_match'
 if not q['cached_support_count']:return 'no_cached_box_iou05'
 if not q['clean_support_count']:return 'cached_support_ownership_unknown'
 if q['source_tie']:return 'multiple_latest_source_tracks'
 if not q['source_track']:return 'no_prior_source_anchor'
 if not q['source_clean']:return 'source_identity_uncertain_or_drifted'
 if not q['source_live']:return 'source_expired_or_absent'
 if not q['source_confirmed']:return 'source_not_confirmed'
 if not q['eligible_candidate_count']:return 'low_gap_scope_excludes_source'
 if not q['gate_passing_count']:return 'iou_gate_excludes_clean_target'
 if not q['actual_target_edges']:
  if q['source_selected_det'] is not None:return 'source_consumed_before_target_stage'
  if q['target_consumed']:return 'target_consumed_before_source_stage'
  return 'no_actual_target_edge_other'
 if not q['feature_valid_target_edges']:return 'appearance_unavailable_on_target_edges'
 if q['max_actual_target_reward']<=0:return 'nonpositive_target_reward'
 if q['source_selected_owner'] is not None and q['source_selected_owner']!=q['gt_id']:
  if q['selected_reward'] is not None and q['selected_reward']>q['max_actual_target_reward']+1e-10:return 'ranking_prefers_other_GT'
  return 'assignment_competition_other_GT'
 if q['source_selected_det'] is not None:return 'selected_ambiguous_detection'
 return 'assignment_competition_unmatched'
