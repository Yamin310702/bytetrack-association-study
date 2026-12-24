"""Offline GT stage audit; never called by retention policy or tracker."""
import common101 as c
import numpy as np,json,csv,gzip,pickle,collections,bisect
from features import assign

def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def main():
 p=c.verify();assert (c.OUT/'trace_complete.json').exists();cases=json.loads((c.OUT/'FN_cases.json').read_text());native=list(csv.DictReader((c.a.OUT/'tracking/external/CLEAR_matches.csv').open()));hist=collections.defaultdict(list)
 for r in native:
  if r['variant'].startswith('raw_s'):hist[r['sequence'],int(r['variant'].split('s')[-1]),int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for v in hist.values():v.sort()
 owner=c.module('v101_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;details=[];root=c.Path(c.V96.verify()['data_root'])/'train'
 for seq in p['selected']:
  gt=np.loadtxt(root/seq/'gt/gt.txt',delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,int(gt[:,0].max())+1)}
  with np.load(c.V96.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  frames={};events={s:collections.defaultdict(list) for s in p['seeds']}
  with gzip.open(c.OUT/'traces'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:fr=pickle.load(h)
    except EOFError:break
    frames[fr['frame']]=fr
    for s in p['seeds']:
     for ev in fr['methods'][s]['events']:events[s][ev['track_id']].append(ev)
  oc={}
  def own(f,k):
   if (f,k) not in oc:oc[f,k]=owner(dd[off[f-1]+k,:4],gg.get(f,np.zeros((0,9))))
   return oc[f,k]
  for case in cases:
   if case['sequence']!=seq:continue
   s=case['seed'];f=case['frame'];g=case['GT'];k=case['baseline_det'];fr=frames[f]['methods'][s];same=next((e for e in fr['events'] if e['det_index']==k),None)
   if case['kind']!='useful_box_not_emitted':emission='useful_output_exists_native_assignment_competition'
   elif same and same['stage']=='birth':emission='high_score_new_birth_pending_confirmation'
   elif same:raise AssertionError((case,'updated detection should emit',same))
   elif case['score']<.6:emission='unmatched_low_score_no_birth_or_output'
   else:raise AssertionError((case,'unmatched high must birth'))
   hh=hist[seq,s,g];i=bisect.bisect_left(hh,(f,-1));previous=hh[i-1] if i else None;priorraw=None;source=None;edges=[];past=[];prior_event=None
   if previous:
    pf,canon=previous;old=frames[pf]['methods'][s];j=np.flatnonzero(old['decoded'][s][:,1]==canon);assert len(j)==1;priorraw=int(old['outputs'][j[0],1]);source=next((q for q in fr['pre'] if q['id']==priorraw),None);prior_event=next((e for e in fr['events'] if e['track_id']==priorraw),None);past=[(e['frame'],own(e['frame'],e['det_index'])) for e in events[s][priorraw] if e['frame']<f][-2:]
    for st in fr['stages']:
     if priorraw not in st['ids'] or k not in st['indices']:continue
     ii=st['ids'].index(priorraw);jj=st['indices'].index(k);reward=st['reward'];base=st['base_reward'];basepairs=assign(base,st['allowed']) if base is not None else st['pairs'];edges.append(dict(stage=st['stage'],IoU=float(st['overlap'][ii,jj]),minimum=st['minimum'],allowed=bool(st['allowed'][ii,jj]),base_reward=float(base[ii,jj]) if base is not None else None,new_reward=float(reward[ii,jj]) if reward is not None else None,base_selected=(ii,jj) in basepairs,new_selected=(ii,jj) in st['pairs'],source_choice=next((st['indices'][j] for i,j in st['pairs'] if i==ii),None)))
   alive=source is not None and source['confirmed'] and f-source['last_seen']-1<=fr['config']['max_missed'];veto=any(e['allowed'] and e['base_reward'] is not None and e['base_reward']>0 and e['new_reward']<=0 for e in edges);clean=len(past)==2 and all(x[1]==g for x in past) and own(f,k)==g;teacher_selected_rejected=any(e['base_selected'] and not e['new_selected'] for e in edges)
   if not previous:block='no_previous_V100_native_match_for_GT'
   elif not alive:block='prior_raw_source_expired_or_absent'
   elif prior_event and prior_event['det_index']!=k:block='prior_source_used_another_detection'
   elif veto:block='base_positive_to_neural_nonpositive'
   elif any(e['allowed'] and e['new_reward'] is not None and e['new_reward']>0 for e in edges):block='positive_edge_lost_global_assignment'
   elif any(e['allowed'] for e in edges):block='eligible_reward_nonpositive_without_positive_flip'
   elif edges:block='IoU_gate_rejected'
   elif case['score']<.6 and f-source['last_seen']-1>fr['config']['low_recovery_gap']:block='low_score_gap_ineligible'
   else:block='not_in_same_stage_candidate_pool'
   row={**case,'emission_stage':emission,'current_detection_unique_owner':own(f,k),'previous_native_match':previous,'previous_raw_ID':priorraw,'prior_source_blocker':block,'clean_prior_and_current_GT':clean,'base_positive_neural_nonpositive':veto,'same_state_teacher_selected_neural_rejected':teacher_selected_rejected};details.append(dict(case=row,prior_source_pre=source,prior_source_current_event=prior_event,prior_last2_crop_owners=past,prior_source_edges=edges,current_detection_event=same))
 result=[]
 for s in p['seeds']:
  rr=[d['case'] for d in details if d['case']['seed']==s];om=[r for r in rr if r['kind']=='useful_box_not_emitted'];result.append(dict(seed=s,lost_GT_frames=len(rr),pure_omission_frames=len(om),emission_stages=dict(collections.Counter(r['emission_stage'] for r in rr)),omission_prior_blockers=dict(collections.Counter(r['prior_source_blocker'] for r in om)),clean_same_person_score_veto=sum(r['clean_prior_and_current_GT'] and r['base_positive_neural_nonpositive'] for r in om),clean_same_state_teacher_selected_rejected=sum(r['clean_prior_and_current_GT'] and r['same_state_teacher_selected_neural_rejected'] for r in om)))
 c.save(c.OUT/'FN_stage_summary.json',result);(c.OUT/'FN_stage_evidence.json').write_text(json.dumps(details,default=plain,indent=2));c.write(c.OUT/'FN_stage_cases.csv',[{k:json.dumps(v,default=plain) if isinstance(v,(list,dict)) else v for k,v in d['case'].items()} for d in details]);print(json.dumps(result,indent=2));c.verify()
if __name__=='__main__':main()
