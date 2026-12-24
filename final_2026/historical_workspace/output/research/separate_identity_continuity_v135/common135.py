from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'v129_teacher_protection_v133'));import common133 as parent
data=parent.data;save=parent.save;write=parent.write;sha=parent.sha
AUDIT=ROOT/'label_feature_audit_v134/results'
MODES=['continuity_only','split_targets']
REFS={'V129':'V129','V133_guard':'V95_guard','V133_mask':'V129_mask','V133_distill':'V129_distill'}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 old=parent.verify();p={k:old[k] for k in ['inputs','GT','seeds','biases','primary_seed','train_end','scenes','excluded','models','warmstarts']}
 files=[data.OUT/f for f in ['examples.pkl','source_aux.pkl','temporal_rivals.pkl']]+[AUDIT/f for f in ['natural_audit.pkl','probe_audit.pkl','source_conflict_audit.json']]+[parent.parent.OUT/'probe_examples.pkl',parent.OUT/'candidate_scores.csv',parent.OUT/'selection.json']
 files += sorted((parent.OUT/'teacher_targets').glob('*.json'))
 files += [data.OUT/'features'/f'{r["scene"]}.pkl.gz' for r in p['inputs']]
 for seq in p['scenes']:
  for seed in p['seeds']:
   for ref,archived in REFS.items():files.append(parent.OUT/'tracking/train/MOT17/trackers'/f'{archived}_s{seed}'/'data'/f'{seq}.txt')
 files.append(parent.OUT/'tracking/train/metrics.csv')
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=MODES,references=REFS,
  optimizer=dict(updates=60,lr=.001,weight_decay=.0001,clip=5),identity_weight=1.,identity_logit_bound=1.,teacher_weight=5.,
  identity_labels='Distinct derived identity_labels; never rewrite originals. Natural eligible: known equal source high-anchor/targetGT=>1, different=>0, but mask recent OR tail12 source conflicts and unknown anchors/target. Includes clean same-person wrong-prior as identity1, continuity0. Probe selected original labels>=0 only, same masks; selected contradictory/unknown-anchor negatives remain continuity augmentation unused. Unknown/masked not negative.',
  architecture='V129 2226-parameter source/conflict/continuity branch warmstart unchanged at step0. Add context64->16ReLU->1 physical-person head (1057params), final weights/bias zero. z_action=z_continuity - tanh(z_person).detach(), fixed coefficient1. Score=base-4sigmoid(z_action); original no_match/bias unchanged. Bound is in logit space. Identity receives ONLY identity BCE gradients, no action/prior/distillation gradients. Source encoder/conflict/head learn natural safe raw-ID continuity. 3283 trainable params split; control2226 (person head frozen and contribution0). No GT/prior-ID/flag added at runtime.',
  loss='Same natural V129 objective+V130decision_loss (original continuity action labels)+5mean(fused_action_logit - frozenV129_logit)^2 on GTverified V129 actual correct natural teacher actions only. Source-conflict aux and temporal losses retained. Split adds class-balanced physical-identity BCE, average of natural and V132 selected-probe domain losses. No probe continuity BCE/query/ranking/distillation: synthetic anchored identity does not establish a natural prior-ID target. Teacher GTknown0/unknown never imitated.',
  control='continuity_only is matched NEW 60-update continuation with natural-only continuity/protection, no person-head loss/contribution. Not an exact V133 training control; architecture/target change includes moving probe supervision to identity. Both arms start same V129 weights; primary split vs continuity_only isolates added person head. Frozen V129 plus ALL3 V133 arms compared separately.',
  checkpoint='FIXED final update60 for every arm/seed/fold, chosen BEFORE training. Log held-prefix losses for diagnosis only; no checkpoint/hyperparameter/threshold selection from validation or tracking metrics. No post-result extra budget.',
  split='Wholeheld04/05/11videoexcludedfromnatural/probe/sourceaux/temporal/teacherfit. Other9fullregisteredTRAINvideosonly. Three paired seeds. Frozen V129 normalizers/base/YOLO/OSNet/rawtracks/EMA/gaps/gates/Decoder/bias unchanged. No independent wholepipeline validation claim: repeateddevelopment/newheadfoldsonly.',
  evaluation='Original974TRAINprefixframes04=367,05=292,11=315, native completeprefix TrackEval. Reproduce copyinitV129 arrays exactly, copy original4reference frozen predictions byte-for-byte (same input hashes), replay2newarms. Lock all predictions/models before GTmetrics. FN/FP/IDSW/IDF1/HOTA/Frag/IDTP per scene+combined ALL3seeds. No new detector/tracker lifecycle run.',
  success='Primary split_targets passes requested goal only if every scene+combined everyseed FN<=ref,IDSW<=ref,IDF1>=ref (tol1e-9) for EACH of V129 and ALL3V133referencearms, and primaryseedcombinedIDSW strictlylowerthaneachreference. Report pairwise passes and continuity-only ablation separately; no promotion based on seed averaging. Even if passes, developmentresultonly; no protected test.',
  scope='OnlyMOT17TRAIN02/04/05/09/10/11/13 and DanceTRAIN0001/0002/0006. NO0016/0020orotherprotected/comparisondata. No GT at runtime, case-specific masks, hardcoded frame/ID exceptions, or inputfeatureexpansion.',
  input_hashes={str(f):sha(f) for f in files},dependencies={str(ROOT/f):sha(ROOT/f) for f in ['conflict_rivalry_relink_v129/model129.py','conflict_rivalry_relink_v129/train129.py','decision_margin_relink_v130/train130.py','frozen_validation_v96/decoder96.py']},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_label_derivation_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h,(f,'changed after freeze')
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p

