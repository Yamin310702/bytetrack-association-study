"""Posthoc metrics on fixed cohorts; never selects or tunes policy parameters."""
import common86 as a
import json,csv,numpy as np,collections
from types import SimpleNamespace
read=lambda f:list(csv.DictReader(f.open()))
def main():
 p=a.verify();parent=a.c.b.c.verify();owner=a.module('v86_offline_owner',a.ROOT/'recovery_failure_audit_v43/labels.py').owner;added=json.loads((a.OUT/'added_gate_edges.json').read_text());writes=json.loads((a.OUT/'appearance_writes.json').read_text());labeled=[];wl=[]
 for inp in parent['full_inputs']:
  seq=inp['sequence'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['info']['validation_frames']+1)}
  for r in [r for r in added if r['scene']==seq]:
   src=[owner(b,gg[f]) for f,b in zip(r['source_frames'],r['source_boxes'])];s=src[0] if len(src)==2 and src[0] is not None and src[0]==src[1] else None;d=owner(r['candidate_box'],gg[r['frame']]);lab='unknown' if s is None or d is None else 'same_person' if s==d else 'different_person';labeled.append(dict(scene=seq,frame=r['frame'],stage=r['stage'],source_track=r['source_track'],det_index=r['det_index'],source_GT=s,candidate_GT=d,label=lab,selected=r['selected'],d2=r['d2'],cosine=r['cosine'],prediction_IoU=r['prediction_IoU']))
  for r in [r for r in writes if r['scene']==seq]:
   b=np.array(r['candidate_box']);g=gg[r['frame']];bb=g[:,2:6].copy();bb[:,2:]+=bb[:,:2];area=max(float((b[2:]-b[:2]).prod()),1e-12);inter=np.maximum(np.minimum(b[2:],bb[:,2:])-np.maximum(b[:2],bb[:,:2]),0).prod(1);ctr=(bb[:,:2]+bb[:,2:])/2;inside=((ctr>b[:2])&(ctr<b[2:])).all(1);valid=(g[:,6]!=0)&(g[:,7]==1);multi=int((valid&inside&(inter/area>=.2)).sum())>=2;own=owner(b,g);wl.append(dict(scene=seq,frame=r['frame'],track_id=r['track_id'],stage=r['stage'],blocked=not r['write_allowed'],unique_owner=own,multiple_GT_centres=multi,diagnostic='multiple_GT_centres' if multi else 'unique_owner' if own is not None else 'unknown_other'))
 a.write(a.OUT/'added_gate_edge_labels.csv',labeled);a.write(a.OUT/'appearance_write_labels.csv',wl)
 episodes=read(a.OUT/'occlusion_episodes.csv');by={(r['method'],r['episode']):r for r in episodes};old=read(a.c.HERE/'failure_audit/cases35.csv');target=[r for r in old if r['primary_category']=='IoU_gate_rejection'];assert len(target)==7;targetrows=[]
 for r in target:
  for method in p['methods']:
   e=by[method,r['episode']];edges=[x for x in labeled if x['scene']==r['scene'] and str(x['source_track'])==e['old_ID'] and x['candidate_GT']==int(r['GT']) and int(e['return_frame'])<=x['frame']<=int(e['return_frame'])+4] if method=='gate_only' else []
   targetrows.append(dict(method=method,episode=r['episode'],scene=r['scene'],GT=r['GT'],return_frame=r['return_frame'],outcome=e['category'],safe=e['safe_same'],handoff=e['old_ID_handoff'],correct_extra_edges=len(edges),correct_extra_edges_selected=sum(x['selected'] for x in edges)))
 a.write(a.OUT/'gate7_comparison.csv',targetrows)
 baselinehandoffs=[r for r in episodes if r['method']=='V82' and r['old_ID_handoff']=='True'];hh=[]
 for r in baselinehandoffs:
  for method in p['methods']:
   e=by[method,r['episode']];hh.append(dict(method=method,episode=r['episode'],scene=r['scene'],GT=r['GT'],old_ID=e['old_ID'],outcome=e['category'],handoff=e['old_ID_handoff'],safe=e['safe_same']))
 a.write(a.OUT/'handoff9_comparison.csv',hh)
 trans=a.module('v86_transition_metric',a.ROOT/'recovery_gap_v85/transitions85.py').measure(a.OUT/'tracking/validation',p['boundaries']);a.write(a.OUT/'track_GT_transitions.csv',trans);metrics={r['variant']:r for r in read(a.OUT/'tracking/validation/combined_metrics.csv')};base=metrics['V82'];decisions=[]
 for method in ['gate_only','overlap_hold']:
  common=[r['episode'] for r in episodes if r['method']=='V82' and r['old_ID'] and by[method,r['episode']]['old_ID']];old_safe=sum(by['V82',k]['safe_same']=='True' for k in common);new_safe=sum(by[method,k]['safe_same']=='True' for k in common);newhandoffs=[k for k in common if by['V82',k]['old_ID_handoff']=='False' and by[method,k]['old_ID_handoff']=='True'];removed=[k for k in common if by['V82',k]['old_ID_handoff']=='True' and by[method,k]['old_ID_handoff']=='False'];delta={k:float(metrics[method][k])-float(base[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']};fails=[k for k in ['FP','FN','IDSW','Frag'] if delta[k]>0]+[k for k in ['IDF1','HOTA'] if delta[k]<0]
  if new_safe<old_safe:fails.append('paired_safe_return')
  if newhandoffs:fails.append('new_handoff_episodes')
  totaltrans=sum(x['method']==method for x in trans);basetrans=sum(x['method']=='V82' for x in trans)
  if totaltrans>basetrans:fails.append('whole_video_GT_transitions')
  allbefore=sum(r['method']=='V82' and r['safe_same']=='True' for r in episodes);allafter=sum(r['method']==method and r['safe_same']=='True' for r in episodes)
  if allafter<allbefore:fails.append('all_GT_safe_return')
  decisions.append(dict(method=method,deltas=delta,common_anchor=len(common),paired_safe_before=old_safe,paired_safe_after=new_safe,all_GT_safe_before=allbefore,all_GT_safe_after=allafter,new_handoff_episodes=newhandoffs,removed_handoff_episodes=removed,whole_video_GT_transitions=totaltrans,baseline_transitions=basetrans,failed_conditions=fails,passes_safety=not fails))
 edgecounts=dict(collections.Counter(r['label'] for r in labeled));selectedcounts=dict(collections.Counter(r['label'] for r in labeled if r['selected']));writecounts={key:dict(collections.Counter(r['diagnostic'] for r in wl if r['blocked']==blocked)) for key,blocked in [('blocked',True),('written_by_policy',False)]}
 a.save(a.OUT/'summary.json',dict(metrics=metrics,decisions=decisions,added_gate_edges=len(labeled),edge_labels=edgecounts,selected_added_labels=selectedcounts,write_proxy_counts=writecounts,gate_target_episodes=7,baseline_handoff_episodes=9,no_independent_test=True,no_combined_arm=True,passive_bank_not_used_for_matching=True,no_causal_proof_of_mixed_crop_hypothesis=True))
 print(json.dumps(dict(decisions=decisions,edge_labels=edgecounts,selected_added_labels=selectedcounts,write_proxy_counts=writecounts),indent=2))
if __name__=='__main__':main()
