from pathlib import Path
import sys,json,datetime,collections
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'selective_pending_v106'));import common106 as a
save=a.save;write=a.write;sha=a.sha;module=a.module

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=a.verify();actions=json.loads((a.OUT/'external_action_GT_audit.json').read_text());targets=[]
 for seq in p['selected']:
  for seed in p['seeds']:
   rr=[r for r in actions if r['scene']==seq and r['method']==f'raw_s{seed}'];targets.append(dict(sequence=seq,seed=seed,phase=f'{seq}_s{seed}',pending_actions=[dict(frame=r['frame'],new_ID=r['new_ID'],old_ID=r['old_ID'],semantic_label=r['semantic_label']) for r in rr]))
 d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_plan_sha256=sha(a.OUT/'plan.json'),parent_audit_sha256=sha(a.OUT/'external_action_GT_audit.json'),parent_prediction_lock_sha256=sha(a.OUT/'external_complete.json'),targets=targets,excluded=p['excluded'],scope='Read-only auditofENABLEDRAWV106τ0/pendingbias0/minwait1. Training-selectedV106isOFFandidenticalV95,soitsoutputsareNOTtheextra-switcharm. No newtraining/tuning/settings/seedselection,no0016/0020imagesGT. Already-auditeddevelopmentdata,notnewvalidation.',separation='Two axes:eventmechanism(directdelayedcommit,collisionreset,changedimmediaterelink/earlierpublication/downstream) AND conservativeGTsemantic(correctperson/priorrawID,differentperson,samepersonwrongprior,unknown). WrongpersonanddelayedchangeCANoverlap;doNOTforceexclusivebinaryclasses. Originalauditlabelsunknownremainunknown,not relabeledfrommetrics.',interventions='ForEVERYoneof31originalpendingcommits,replayrejectthisdecisiononceandRETIREthispendingquery(noalternativeorretry). Allothercausalimmediate/pendingdecisionsandcollisionguardsrecomputed. Rejectiononlyifcurrentglobalassignmentwouldrealizeoriginalnew→oldpair;singleinterventionprefixmustmatchoriginalandapplyonce. AlsoGT-defineddiagnosticgroups(originalknownwrongperson,correctpersonprior,wrongprior,unknown) rejectonlythoseoriginaldecisionswhenrealized;notdeployablepolicies. DisableALLpendingcontrolmustreproduceV95exact. Joint/singleeffectsnondadditive;reporteventremoved/movedandfullsequenceFN/IDSW/IDF1/HOTA. EveryinterventionoutputbeforefirstchangebyteexactrawV106;no retroactiverewrite.',evaluation='Samefixedrawboxes/scores/order;nativefullsequenceCLEAR+Identity+HOTAwithsameDO_PREPROCFalse. ExactintroducedandremovedGT-frameIDSWkeys,notnet-onlycounts. CausalGTevidenceofflineonly;rawreplay/diagnosticdesignnotGTat-runtime.EndpointsdoNOTconstituteanewbettermodel.',sources={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common107.py','replay107.py']});save(OUT/'plan.json',d);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 a.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(a.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(a.OUT/'external_action_GT_audit.json')==p['parent_audit_sha256'];assert sha(a.OUT/'external_complete.json')==p['parent_prediction_lock_sha256']
 for f,h in p['sources'].items():assert sha(H/f)==h
 return p
