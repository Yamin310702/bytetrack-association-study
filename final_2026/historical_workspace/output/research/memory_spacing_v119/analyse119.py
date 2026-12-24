import common119 as c
import json,pickle,csv
p=c.verify();assert(c.OUT/'decision.json').exists();aa=json.loads((c.OUT/'train_actions.json').read_text());lab={(r['scene'],r['frame'],r['new_ID']):r for r in pickle.load((c.parent.OUT/'natural.pkl').open('rb'))}
def key(a):return a['scene'],a['frame'],a['new_ID'],a['old_ID']
def evidence(k):
 r=lab[k[:3]];return dict(scene=k[0],frame=k[1],new_ID=k[2],old_ID=k[3],safe_prior_label=int(r['labels'][r['candidate_IDs'].index(k[3])]))
changes=[];exact=[]
for seed in p['seeds']:
 new={key(a) for a in aa if a['method']==f'spacing1_s{seed}'}
 for ref in [f'V95_s{seed}',f'control_s{seed}']:
  old={key(a) for a in aa if a['method']==ref};changes.append(dict(seed=seed,reference=ref,added=[evidence(k) for k in sorted(new-old)],removed=[evidence(k) for k in sorted(old-new)]))
 for scene in p['selection_scenes']:
  root=c.OUT/'tracking/train/MOT17/trackers';same=(root/f'spacing1_s{seed}/data/{scene}.txt').read_bytes()==(root/f'control_s{seed}/data/{scene}.txt').read_bytes();exact.append(dict(seed=seed,scene=scene,exact=same))
ctx=json.loads((c.OUT/'train_contexts.json').read_text());cases=json.loads((c.OUT/'positive_cases.json').read_text());subset=[r for r in cases if r['scene'] in p['selection_end'] and r['frame']<=p['selection_end'][r['scene']]];audit=json.loads((c.OUT/'audit_complete.json').read_text());ev=json.loads((c.OUT/'evaluation_complete.json').read_text());stats={arm:sum(r['banks'][arm]['stats']['writes'] for r in audit['per_scene']) for arm in ['original','spacing1']};switch=[];matches=list(csv.DictReader((c.OUT/'tracking/train/CLEAR_matches.csv').open()))
for seed in p['seeds']:
 for ref in [f'V95_s{seed}',f'control_s{seed}']:
  base={(r['sequence'],r['frame'],r['gt_id']):r for r in matches if r['variant']==ref};new={(r['sequence'],r['frame'],r['gt_id']):r for r in matches if r['variant']==f'spacing1_s{seed}'}
  for k in sorted(set(base)|set(new)):
   bs=k in base and base[k]['IDSW']=='True';ns=k in new and new[k]['IDSW']=='True'
   if bs!=ns:switch.append(dict(seed=seed,reference=ref,scene=k[0],frame=int(k[1]),GT=int(k[2]),reference_ID=int(base[k]['track_id']) if k in base else None,new_ID=int(new[k]['track_id']) if k in new else None,reference_switch=bs,new_switch=ns))
c.save(c.OUT/'action_changes.json',changes);c.write(c.OUT/'switch_changes.csv',switch);c.save(c.OUT/'analysis.json',dict(tracking_queries=len(ctx),changed_memory_queries=sum(r['changed_memory'] for r in ctx),old_ready_pair_total=sum(r['original_ready_pairs'] for r in ctx),new_ready_pair_total=sum(r['new_ready_pairs'] for r in ctx),native_positive_cases=len(subset),native_old_positive_ready=sum(r['old_ready'] for r in subset),native_new_positive_ready=sum(r['new_ready'] for r in subset),newly_ready_positive_cases=[r for r in cases if r['new_ready'] and not r['old_ready']],full_train_write_events=stats,prediction_file_controls=exact,identical_prediction_files_vsV118=sum(r['exact'] for r in exact),all9prediction_files_identical_toV118=all(r['exact'] for r in exact),decision_differences=changes,switch_changes=switch,independent_IDTP_checks=ev['independent_IDTP_checks'],archived_metric_rows_exact=ev['archived_metric_rows_exact']));print('V119: changed contexts',sum(r['changed_memory'] for r in ctx),'/',len(ctx),'; identical prediction files',sum(r['exact'] for r in exact),'/9; fullTRAINwrites',stats);c.verify()
