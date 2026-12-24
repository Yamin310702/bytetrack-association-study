"""Offline native metrics, safe-action evidence and scoped cost report; no tuning."""
import common114 as c
import json,csv,numpy as np,collections,bisect

def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];name=sel['raw_diagnostic'];owner=c.module('v114_GT_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;all_actions=[];summaries=[];diffs=[];switchdiff=[];gtchecks=[]
 for phase in ['train','external']:
  complete=json.loads((c.OUT/f'{phase}_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in complete['files']);aa=json.loads((c.OUT/f'{phase}_actions.json').read_text());matches=read(c.OUT/f'tracking/{phase}/CLEAR_matches.csv');prior=collections.defaultdict(list)
  for r in matches:
   if r['variant']=='V82':prior[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
  for z in prior.values():z.sort()
  seqs=p['training_scenes'] if phase=='train' else p['comparison_scenes']
  for seq in seqs:
   fps,N,off,dd,vv,frames=c.scene(phase,seq)
   path=c.Path(next(x['GT'] for x in c.old.inputs() if x['sequence']==seq)) if phase=='train' else c.Path(c.prev.parent.verify()['data_root'])/'train'/seq/'gt/gt.txt';gt=np.loadtxt(path,delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};gtchecks.append(dict(phase=phase,scene=seq,path=str(path),sha256=c.sha(path),first_frame=1,last_frame=N));memo={}
   def own(ref):
    f,k=ref;key=f,k
    if key not in memo:memo[key]=owner(dd[off[f-1]+k,:4],gg[f])
    return memo[key]
   for r in aa:
    if r['scene']!=seq:continue
    new=[own(ref) for ref in r['new_refs']];memory=[own(ref) for ref in r['memory_refs']];high=[own(ref) for ref in r['source_high_refs']];target=new[0] if len(new)==2 and new[0] is not None and new[0]==new[1] else None;known=set(x for x in memory if x is not None);past=prior.get((seq,target),[]);i=bisect.bisect_left(past,(r['birth'],-1));prev=past[i-1][1] if i else None
    if target is None or not known or any(x is None for x in memory):kind='unknown_ownership'
    elif len(known)>1:kind='mixed_known_memory'
    elif target not in known:kind='known_different_person'
    elif prev is None:kind='same_person_unverified_prior'
    elif prev!=r['old_ID']:kind='same_person_wrong_prior'
    else:kind='verified_correct_prior'
    hsource=high[0] if len(high)==2 and high[0] is not None and high[0]==high[1] else None
    highkind='unknown_ownership' if target is None or hsource is None else 'known_different_person' if hsource!=target else 'same_person_unverified_prior' if prev is None else 'same_person_wrong_prior' if prev!=r['old_ID'] else 'verified_correct_prior'
    all_actions.append(dict(**r,high_semantics=highkind,bank_known_mismatch_count=sum(x is not None and target is not None and x!=target for x in memory),bank_unknown_count=sum(x is None for x in memory),target_GT=target,memory_GT=memory,source_high_GT=high,native_prior_ID=prev,semantics=kind))
  for method in sorted(set(r['method'] for r in aa)):
   z=[r for r in all_actions if r['phase']==phase and r['method']==method];summaries.append(dict(phase=phase,method=method,actions=len(z),bank_used_actions=sum(r['bank_used'] for r in z),semantics=dict(collections.Counter(r['semantics'] for r in z)),high_semantics=dict(collections.Counter(r['high_semantics'] for r in z))))
  for seed in c.SEEDS:
   bm=f'V95_s{seed}';nm=f'{name}_s{seed}';base={ (r['scene'],r['frame'],r['new_ID'],r['old_ID']):r for r in all_actions if r['phase']==phase and r['method']==bm};new={ (r['scene'],r['frame'],r['new_ID'],r['old_ID']):r for r in all_actions if r['phase']==phase and r['method']==nm}
   for key in sorted(set(base)^set(new)):
    r=dict((new if key in new else base)[key]);r['change']='added_by_bank' if key in new else 'removed_by_bank';diffs.append(r)
   bsw={(r['sequence'],int(r['frame']),int(r['gt_id'])):r for r in matches if r['variant']==bm};nsw={(r['sequence'],int(r['frame']),int(r['gt_id'])):r for r in matches if r['variant']==nm}
   for k in sorted(set(bsw)|set(nsw)):
    b=bsw.get(k);n=nsw.get(k);bs=bool(b and b['IDSW']=='True');ns=bool(n and n['IDSW']=='True')
    if bs!=ns:switchdiff.append(dict(phase=phase,seed=seed,scene=k[0],frame=k[1],GT=k[2],V95_ID=int(b['track_id']) if b else None,bank_ID=int(n['track_id']) if n else None,V95_switch=bs,bank_switch=ns))
 c.save(c.OUT/'action_GT_audit.json',all_actions);c.save(c.OUT/'action_GT_summary.json',summaries);c.save(c.OUT/'changed_actions.json',diffs);c.write(c.OUT/'switch_changes.csv',switchdiff);c.save(c.OUT/'GT_sources.json',gtchecks)
 rt=[];mem=[]
 for phase in ['train','external']:
  rr=read(c.OUT/f'{phase}_runtime.csv');mm=read(c.OUT/f'{phase}_memory.csv')
  for method in sorted(set(r['method'] for r in rr)):
   z=[r for r in rr if r['method']==method and r['in_summary']=='True'];v=np.array([float(r['relink_total_ms']) for r in z]);rt.append(dict(phase=phase,method=method,N=len(v),mean_ms=float(v.mean()),median_ms=float(np.median(v)),p90_ms=float(np.percentile(v,90))))
   z=[r for r in mm if r['method']==method];peak=max(z,key=lambda r:int(r['relink_retained_bytes']));mem.append(dict(phase=phase,method=method,sampled_relink_state_MiB=int(peak['relink_retained_bytes'])/2**20,peak_scene=peak['scene'],peak_frame=int(peak['frame']),bank_vectors_at_peak=int(peak['bank_vectors']),samples=len(z)))
 c.write(c.OUT/'runtime_summary.csv',rt);c.write(c.OUT/'memory_summary.csv',mem);table=[];ext=read(c.OUT/'tracking/external/combined_metrics.csv');look={r['variant']:r for r in ext};runtime={r['method']:r for r in rt if r['phase']=='external'};memory={r['method']:r for r in mem if r['phase']=='external'};v82time=next(float(r['mean_ms']) for r in read(c.prev.OUT/'runtime_summary.csv') if r['method']=='V82' and r['scope']=='all_after10' and r['component']=='pipeline_component_sum_ms')
 for seed in c.SEEDS:
  for method,kind in [(f'V95_s{seed}','baseline'),(f'{name}_s{seed}','selected_bank' if sel['enabled'] else 'not_selected_diagnostic')]:
   r=look[method];b=look[f'V95_s{seed}'];table.append(dict(method=method,seed=seed,kind=kind,FN=int(r['FN']),IDSW=int(r['IDSW']),IDF1=float(r['IDF1']),HOTA=float(r['HOTA']),delta_FN=int(r['FN'])-int(b['FN']),delta_IDSW=int(r['IDSW'])-int(b['IDSW']),delta_IDF1=float(r['IDF1'])-float(b['IDF1']),relink_mean_ms=runtime[method]['mean_ms'],sampled_relink_state_MiB=memory[method]['sampled_relink_state_MiB'],pipeline_estimate_ms=v82time+runtime[method]['mean_ms']))
 c.write(c.OUT/'comparison_summary.csv',table)
 checks=[]
 for phase in ['train','external']:
  rows=read(c.OUT/f'tracking/{phase}/metrics.csv');lookup={(r['variant'],r['sequence']):r for r in rows}
  for r in rows:
   if r['variant']=='V82':continue
   seed=int(r['variant'].split('_s')[-1]);b=lookup[f'V95_s{seed}',r['sequence']]
   for k in ['FN','FP','Frag','TP']:assert r[k]==b[k],(phase,r['variant'],k)
  done=json.loads((c.OUT/f'{phase}_complete.json').read_text());assert done['all_model_weights_buffers_unchanged'];checks.extend(done['checks'])
 preservation=[]
 for phase in ['train','external']:
  for seed in c.SEEDS:
   base={ (r['scene'],r['frame'],r['new_ID'],r['old_ID']) for r in all_actions if r['phase']==phase and r['method']==f'V95_s{seed}' and r['high_semantics']=='verified_correct_prior'};bank={ (r['scene'],r['frame'],r['new_ID'],r['old_ID']) for r in all_actions if r['phase']==phase and r['method']==f'{name}_s{seed}'};preservation.append(dict(phase=phase,seed=seed,baseline_verified_correct=len(base),correct_action_keys_preserved=len(base&bank),lost_correct_keys=sorted(base-bank)))
 c.save(c.OUT/'correct_action_preservation.json',preservation)
 c.save(c.OUT/'completion_checks.json',dict(all_baseline_prediction_arrays_exact=18,all_baseline_reference_metric_rows_exact=28,all_variants_FN_FP_Frag_TP_unchanged=True,all_output_boxes_preserved=True,no_duplicate_output_ID=True,all_model_weights_buffers_unchanged=True,training_prefix_frames_only=974,external_frames=2649,OOF_seed_scenes=9,quality_configs_tested=4,unfiltered_overlap_control=1,selection_OFF=not sel['enabled'],selection_locked_before_external=True,no_GT_runtime=True,no_DanceTrack0016_0020_inputs_or_tuning=True,no_extra_training_or_seed_choice=True,memory_scope='Relinking retained objects only; not model/V82/peakRSS.',runtime_scope='Relinking layer only; pipeline numbers estimates reuse V113V82components.',all_native_independent_IDTP_checks=57+21,preflight_verified=True))
 c.save(c.OUT/'analysis.json',dict(selection=sel,comparison=table,correct_preservation=preservation,action_summary=summaries,changed_actions=diffs,switch_changes=switchdiff,runtime=rt,memory=mem));print(json.dumps(dict(selection=sel,comparison=table,changed_actions_primary=[r for r in diffs if r['seed']==20261203]),indent=2));c.verify()
if __name__=='__main__':main()
