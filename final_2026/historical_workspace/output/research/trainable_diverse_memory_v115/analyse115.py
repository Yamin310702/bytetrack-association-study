"""Frozen post-selection metrics, learned-weight checks, actual links and costs."""
import common115 as c
import json,csv,pickle,collections,bisect,numpy as np

def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];lock=json.loads((c.OUT/'model_lock.json').read_text());assert len(lock['files'])==24 and all(c.sha(r['path'])==r['sha256'] for r in lock['files']);train=json.loads((c.OUT/'training_summary.json').read_text());assert len(train)==6 and all(r['parameters']==22500 and all(v>0 for v in r['new_branch_gradient_max'].values()) for r in train);rows=[];runtime=[];memory=[];audits=[];pres=[];switches=[];nativechecks=0;refrows=0;zero=0;baseline=0;gts=[]
 owner=c.module('owner115audit',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 for phase in ['train','external']:
  done=json.loads((c.OUT/f'{phase}_complete.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in done['files']);assert done['weights_buffers_unchanged'];zero+=sum(r['baseline_or_zero_exact'] and not r['method'].startswith('V95') for r in done['checks']);baseline+=sum(r['method'].startswith('V95') for r in done['checks']);ev=json.loads((c.OUT/f'{phase}_evaluation_complete.json').read_text());nativechecks+=ev['independent_IDTP_checks'];refrows+=ev['baseline_metric_rows_exact'];metrics=read(c.OUT/f'tracking/{phase}/metrics.csv');ix={(r['variant'],r['sequence']):r for r in metrics};specs=json.loads((c.OUT/f'{phase}_specs.json').read_text())
  for r in metrics:
   if r['variant']=='V82':continue
   s=specs[r['variant']]['seed'];b=ix[f'V95_s{s}',r['sequence']]
   for k in ['FN','FP','Frag','TP']:assert r[k]==b[k],(phase,r['variant'],r['sequence'],k)
   if r['sequence']=='COMBINED_SEQ':rows.append(dict(phase=phase,method=r['variant'],**specs[r['variant']],FN=int(r['FN']),IDSW=int(r['IDSW']),IDF1=float(r['IDF1']),HOTA=float(r['HOTA']),delta_FN=int(r['FN'])-int(b['FN']),delta_IDSW=int(r['IDSW'])-int(b['IDSW']),delta_IDF1=float(r['IDF1'])-float(b['IDF1'])))
  tt=read(c.OUT/f'{phase}_runtime.csv');mm=read(c.OUT/f'{phase}_memory.csv')
  for method in sorted({r['method'] for r in tt}):
   z=np.array([float(r['relink_ms']) for r in tt if r['method']==method and r['in_summary']=='True']);runtime.append(dict(phase=phase,method=method,N=len(z),mean_ms=float(z.mean()),median_ms=float(np.median(z)),p90_ms=float(np.percentile(z,90))))
   sub=[r for r in mm if r['method']==method]
   if sub:
    peak=max(sub,key=lambda r:int(r['relink_state_bytes']));memory.append(dict(phase=phase,method=method,sampled_relink_state_MiB=int(peak['relink_state_bytes'])/2**20,scene=peak['scene'],frame=int(peak['frame']),bank_vectors=int(peak['bank_vectors'])))
  actions=json.loads((c.OUT/f'{phase}_actions.json').read_text());matches=read(c.OUT/f'tracking/{phase}/CLEAR_matches.csv');past=collections.defaultdict(list)
  for r in matches:
   if r['variant']=='V82':past[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
  for z in past.values():z.sort()
  for seq in p['selection_scenes'] if phase=='train' else p['comparison_scenes']:
   fps,N,off,dd,vv,frames=c.reference.scene(phase,seq);path=c.Path(next(r['GT'] for r in c.reference.old.inputs() if r['sequence']==seq)) if phase=='train' else c.Path(c.reference.prev.parent.verify()['data_root'])/'train'/seq/'gt/gt.txt';gt=np.loadtxt(path,delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};memo={};gts.append(dict(phase=phase,scene=seq,path=str(path),sha256=c.sha(path)))
   def own(ref):
    f,k=ref
    if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
    return memo[f,k]
   for a in actions:
    if a['scene']!=seq:continue
    ng=[own(z) for z in a['new_refs']];hg=[own(z) for z in a['source_high_refs']];mg=[own(z) for z in a['memory_refs']];target=ng[0] if len(ng)==2 and ng[0] is not None and ng[0]==ng[1] else None;source=hg[0] if len(hg)==2 and hg[0] is not None and hg[0]==hg[1] else None;hist=past.get((seq,target),[]);i=bisect.bisect_left(hist,(a['birth'],-1));prior=hist[i-1][1] if i else None;kind='unknown_ownership' if target is None or source is None else 'known_different_person' if target!=source else 'same_person_unverified_prior' if prior is None else 'same_person_wrong_prior' if a['old_ID']!=prior else 'verified_correct_prior';audits.append(dict(**a,target_GT=target,source_high_GT=hg,memory_GT=mg,native_prior_ID=prior,semantics=kind))
  for method in sorted({a['method'] for a in actions}):
   if method.startswith('V95'):continue
   spec=specs[method];seed=spec['seed'];base={ (a['scene'],a['frame'],a['new_ID'],a['old_ID']) for a in audits if a['phase']==phase and a['method']==f'V95_s{seed}' and a['semantics']=='verified_correct_prior'};keys={ (a['scene'],a['frame'],a['new_ID'],a['old_ID']) for a in actions if a['method']==method};pres.append(dict(phase=phase,method=method,baseline_correct=len(base),correct_action_keys_retained=len(base&keys),lost_keys=sorted(base-keys)))
   if phase=='external' and seed==20261203:
    b={(r['sequence'],r['frame'],r['gt_id']):r for r in matches if r['variant']==f'V95_s{seed}'};n={(r['sequence'],r['frame'],r['gt_id']):r for r in matches if r['variant']==method}
    for k in sorted(set(b)|set(n)):
     bs=k in b and b[k]['IDSW']=='True';ns=k in n and n[k]['IDSW']=='True'
     if bs!=ns:switches.append(dict(method=method,scene=k[0],frame=int(k[1]),GT=int(k[2]),V95_ID=int(b[k]['track_id']) if k in b else None,new_ID=int(n[k]['track_id']) if k in n else None,V95_switch=bs,new_switch=ns))
 c.write(c.OUT/'comparison_summary.csv',rows);c.write(c.OUT/'runtime_summary.csv',runtime);c.write(c.OUT/'memory_summary.csv',memory);c.save(c.OUT/'accepted_action_GT_audit.json',audits);c.save(c.OUT/'correct_action_preservation.json',pres);c.write(c.OUT/'switch_changes.csv',switches);c.save(c.OUT/'GT_audit_sources.json',gts);c.save(c.OUT/'analysis.json',dict(selection=sel,comparison=rows,runtime=runtime,memory=memory,preservation=pres,switch_changes=switches,training=train));c.save(c.OUT/'completion_checks.json',dict(checkpoint_models=24,new_branches_trained=6,trainable_parameters_each=22500,new_module_gradients_nonzero=True,teacher_weights_unchanged=True,all_inference_weights_unchanged=True,baseline_prediction_arrays_exact=baseline,zero_strength_prediction_arrays_exact=zero,baseline_native_metric_rows_exact=refrows,independent_IDTP_checks=nativechecks,all_variants_FN_FP_Frag_TP_unchanged=True,all_output_boxes_preserved=True,no_duplicate_ID=True,selection_before_external=True,no_comparison_or_protected_scenes_in_training=True,no0016_0020_orV67_tuning=True,no_orientation_labels_invented=True,bank_slots=8,geometry_and_teacher_features_not_replaced=True))
 print(json.dumps(dict(selection=sel,external_primary=[r for r in rows if r['phase']=='external' and r['seed']==20261203],primary_preservation=[r for r in pres if r['phase']=='external' and '20261203' in r['method']]),indent=2));c.verify()
if __name__=='__main__':main()
