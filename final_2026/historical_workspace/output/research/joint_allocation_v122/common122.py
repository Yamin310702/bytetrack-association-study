from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'learned_relink_v95'));import common95 as parent
sys.path.insert(0,str(ROOT/'frozen_validation_v96'))
save=parent.save;write=parent.write;sha=parent.sha;module=parent.module
SEEDS=[20261201,20261202,20261203]
MARGINS={'joint_m0':0.,'joint_m025':.25,'joint_m050':.5,'joint_m100':1.}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 t=parent.verify();q=parent.a.a.verify();selection=json.loads((parent.OUT/'selection.json').read_text());inputs=[x for x in parent.inputs() if x['sequence'] in t['scenes']];models=[]
 for seed in SEEDS:
  for seq in t['scenes']:
   f=parent.OUT/'models'/f's{seed}'/'oof'/f'{seq}.pt';models.append(dict(seed=seed,scene=seq,path=str(f),sha256=sha(f)))
 refs=ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers';archives=[]
 for seq in t['scenes']:
  for m in ['V82']+[f'V95_s{s}' for s in SEEDS]:
   f=refs/m/'data'/f'{seq}.txt';archives.append(dict(path=str(f),sha256=sha(f)))
 p=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objective='Step2: one confirmed-active/lost-track allocation over high+low observations, with GT-free large-margin protection for lost-track takeovers. No training or oracle inputs.',scenes=t['scenes'],train_end=t['train_end'],frames=sum(t['train_end'].values()),seeds=SEEDS,primary_seed=20261203,margins=MARGINS,diagnostic_default='joint_m050',models=models,biases={str(s):selection[str(s)]['bias'] for s in SEEDS},inputs=inputs,cache=q['cache'],checkpoint=q['checkpoint'],rank_checkpoint=q['rank_checkpoint'],archives=archives,
 changes='Only confirmed-track association high/low/recovery becomes one global matrix. Same IoU gates(high.3/low.5),low gap0..4,TTLfps,birth.6,tentative confirmation,YOLO640/conf.1/NMS.7,OSNet,learned association scorer,V82motion andV95OOFdecoder/biases. Joint candidate/query features are recomputed over the combined eligible pool; this changes contextual candidate counts/margins, not weights. No appearance weighting/EMA/expiry experiment mixed in.',
 rule='Plan original sequential assignments without mutating state. Compute joint rewards R=log(cos/.8)+(candidate-no_match) for valid appearance pairs, else log(IoU/threshold). Include one zero-reward no-match dummy per row. If a lost row seeks an incumbent-owned detection, require Rnew-max(0,Rincumbent)>=mu AND Rnew-max(0,bestOtherRowCandidate)>=mu, both strictlypositive. Then perform ONE final Hungarian solve over allowed joint matrix and update each selected track once. Other eligible active-active/lost-lost allocations may also change; not a pure lost-only intervention. No post-update stealing or output-ID rewrite.',
 matrix='Current high stage already jointly considers confirmed active/lost tracks. New experiment removes sequential high-versus-low and adjacent-versus-recovery allocation priority. Original sequential planner is a no-state-change incumbent reference, not another applied assignment. This implementation incurs its planning overhead.',
 selection='All3seeds every scene AND combined:FN<=same-seedV95,IDSW<=same-seedV95,IDF1>=same-seedV95;primaryseed3 strictcombinedIDSWlower. A single margin must pass all. Among passing choose lower primarycombinedIDSW,larger minimumIDF1delta,larger margin. OtherwiseOFF retainV95. Report every setting and regression. No extra margin or threshold sweep after outcomes.',
 scope='Only original974TRAINprefixes04<=367,05<=292,11<=315. Same-sceneOOFV95relink models; upstream detector/motion/association alreadytrained/developed here, so NOT independent/whole-pipelineOOF validation. No DanceTrack inference/GT/selection in this experiment, particularly0016/0020 and reused0023/24/27 excluded. No new neural/backprop training claimed.',
 replay='Fresh shared frozenYOLOP3 eachframe andbit-exact cachechecks. Separate causal KF/motion/history/EMA/Stream/Decoder per matrix arm, all3V95seeds share raw state only because decoder changes outputIDsonly. No baseline motion correction copied into changed trajectories. Control rawV82 and3decodedV95 predictions must exactly match archives.',
 evaluation='Hash-lock all predictions before nativeGT evaluation. Full-sequence native IDF1/HOTA combination, independentIDTPchecks; FN/FP/IDSW/Frag/HOTA/IDF1 per scene andcombined. GT offline decision audit may label known-correct/wrong/unknown changes after results, never used by policy.',
 excluded=['dancetrack0016','dancetrack0020','dancetrack0008','dancetrack0012','dancetrack0015','dancetrack0023','dancetrack0024','dancetrack0027'],parent_plan_sha256=sha(parent.OUT/'data_plan.json'),selection_sha256=sha(parent.OUT/'selection.json'),checkpoints={f:sha(f) for f in [q['checkpoint'],q['rank_checkpoint']]},codes={f.name:sha(f) for f in H.glob('*.py')})
 assert p['frames']==974 and not set(p['scenes'])&set(p['excluded']);save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_any_trial=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());parent.verify();assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(parent.OUT/'selection.json')==p['selection_sha256'];assert sha(parent.OUT/'data_plan.json')==p['parent_plan_sha256']
 for r in p['cache']+p['models']+p['archives']:assert sha(r['path'])==r['sha256']
 for f,h in p['checkpoints'].items():assert sha(f)==h
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p
