import common98 as c
import json,csv,collections,numpy as np
from assignment import iou_matrix
p=c.verify();P=c.OUT;details=json.loads((P/'case_evidence.json').read_text());summary=json.loads((P/'audit_summary.json').read_text());owner=c.module('v98_enhance_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;native=list(csv.DictReader((c.parent.OUT/'tracking/external/CLEAR_matches.csv').open()));native_owner={(r['sequence'],int(r['frame']),int(r['track_id'])):int(r['gt_id']) for r in native if r['variant']=='V82'}
for seq in p['selected']:
 root=c.parent.parent.verify()['data_root'];gt=np.loadtxt(c.parent.parent.a.Path(root)/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2)
 with np.load(c.parent.parent.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'].copy();dd=z['boxes'].copy()
 for d in details:
  r=d['case']
  if r['sequence']!=seq:continue
  oldevent=d['old_source_current_event'];g=r['GT'];f=r['frame'];oo=None
  if oldevent is not None:oo=owner(dd[off[f-1]+oldevent['det_index'],:4],gt[gt[:,0]==f])
  r['old_source_current_unique_owner']=oo;r['old_source_current_native_GT']=native_owner.get((seq,f,r['raw_old_ID']));prior=d['old_source_last_two_owners'];r['strict_prior_and_current_same_GT']=len(prior)==2 and all(x[1]==g for x in prior) and r['current_unique_owner']==g
  if r['old_source_blocker']=='old_raw_source_used_another_detection':r['occupied_crop_status']='same_GT_duplicate_crop' if oo==g else 'known_foreign_crop' if oo is not None else 'unknown_or_mixed_crop'
  else:r['occupied_crop_status']=None
for s in summary['per_seed']:
 seed=int(s['method'].split('s')[-1]);rr=[d['case'] for d in details if d['case']['seed']==seed];s['occupied_crop_status']=dict(collections.Counter(r['occupied_crop_status'] for r in rr if r['occupied_crop_status'] is not None));s['strict_clean_gate_cases']=sum(r['old_source_blocker']=='IoU_gate_rejected' and r['strict_prior_and_current_same_GT'] for r in rr);s['stable_anchor_occupied_crop_status']=dict(collections.Counter(r['occupied_crop_status'] for r in rr if r['official_stable_across_anchor'] and r['occupied_crop_status'] is not None))
(P/'case_evidence.json').write_text(json.dumps(details,indent=2));c.save(P/'audit_summary.json',summary);c.write(P/'extra_IDSW_cases.csv',[{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in d['case'].items()} for d in details]);print(json.dumps([{k:s[k] for k in ['method','occupied_crop_status','strict_clean_gate_cases','stable_anchor_occupied_crop_status']} for s in summary['per_seed']],indent=2))
# Training-only pilot constraints; no scene-based policy selection.
rows=list(csv.DictReader((P/'tracking/pilot/combined_metrics.csv').open()));by={r['variant']:r for r in rows};pilot=[]
for seed in [20261201,20261202,20261203]:
 a=by[f'V95_s{seed}'];b=by[f'keep_claim_s{seed}'];q=dict(seed=seed,**{f'delta_{k}':float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']});q['safe_improvement']=q['delta_IDSW']<0 and q['delta_FN']<=0 and q['delta_IDF1']>=0;pilot.append(q)
c.save(P/'pilot_analysis.json',dict(results=pilot,rejected=True,reason='No seed reduces IDSW; seed2 IDF1 falls0.064889points. Other seeds have no collisions and are unchanged. Only1training collision, so not robust calibration; full models trained on these prefixes. No evaluation of this rule on DanceTrack, no promotion.'))
print('PILOT',json.dumps(pilot,indent=2))
