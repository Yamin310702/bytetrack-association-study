from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'separate_identity_continuity_v135'));import common135 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
def freeze():
 if (OUT/'plan.json').exists():return verify()
 q=parent.verify();t=json.loads((parent.OUT/'training_complete.json').read_text());p={k:q[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','warmstarts']}
 files=[parent.OUT/f for f in ['training_complete.json','candidate_scores.csv','training_history.csv','diagnosis.json','selection.json','natural_examples.pkl','augmented_examples.pkl','tracking/train/metrics.csv']]+[parent.AUDIT/'natural_audit.pkl']
 files+=sorted((parent.parent.OUT/'teacher_targets').glob('*.json'))
 files+=[data.OUT/'features'/f'{x["scene"]}.pkl.gz' for x in p['inputs']]
 for seq in p['scenes']:
  for seed in p['seeds']:
   for mode in ['continuity_only','split_targets']:files.append(parent.OUT/'tracking/train/MOT17/trackers'/f'{mode}_s{seed}'/'data'/f'{seq}.txt')
   files.append(parent.parent.OUT/'tracking/train/MOT17/trackers'/f'V129_s{seed}'/'data'/f'{seq}.txt')
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),trained_models=[dict(path=r['model'],sha256=r['sha256'],mode=r['mode'],seed=r['seed'],scene=r['held_scene']) for r in t['checks']],
  objective='Read-only mechanism audit V135: why changed score does not change decoded matches; exact f62 seed1 re-link rejection. No training, optimizer, gate/bias/weight fitting or deployment decision.',
  decomposition='For each allowed raw edge on original974TRAINprefixes, log base-no_match-bias b, V129 z0, control zK, split continuity zC, identity logit zp, identity bounded term t=tanh(zp), split fused zF=zC-t. Decompose zF-zK=(zC-zK)-t. Compare score positivity, raw and decoder eligibility, alias exclusions, row-top rank including no-match and actual global assignments. No GT at runtime; join labels after inference only.',
  fixed_diagnostics='Replay frozen V129/control/split and EXACTLY ONE branch counterfactual split_person_muted (same split continuity weights, remove identity term). Not a new learned model/setting candidate; no performance selection or extra training. Validate all27 factualscene/seed output arrays against archives. Counterfactual outputs/actions stored separately and not scored for model selection.',
  f62_intervention='One offline-reference-action diagnostic, seed1 Scene11 only: inject archived V129 new17->old6 alias just before frame62 decoder step, provided IDs are unaliased and no collision. Same frozen split model/features otherwise. Compare resulting entireprefix array to V129 and split reference; exact restoration establishes singledecision sufficiency for observed Scene11 output difference. This is NOT a GT-free runtime fix and is never promoted.',
  thresholds='No threshold sweep. Analytic no-match boundary only: if0<b<4 then acceptability requires z_action<logit(b/4); b<=0 cannot be rescued by this downward-only penalty. Explain original seed-dependent b and penalty shifts. Candidate passing positive boundary still subject to global assignment/aliases.',
  training_scope='Verify entireScene11 excluded from seed1 held11 fit AND teacher targets, so f62 has no direct protection in that model. Audit known-conflict/unknown person masks. Fixed checkpoint histories used only descriptively; no per-loss causal training attribution without intervention.',
  scope='Onlyregistered10TRAINvideos. Replay onlyTRAIN04/05/11originalprefixes. NoDanceTrack0016/0020orotherprotected/comparisondata. Repeateddevelopmentanalysis, not independent validation. Original V129/V133/V135 model/settings/data unchanged.',
  input_hashes={str(f):sha(f) for f in files},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['separate_identity_continuity_v135/model135.py','separate_identity_continuity_v135/train135.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_audit_replay=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p

