"""Separate frozen variant: verified high anchors with uncertain low-history crops."""
from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'long_gap_preservation_v131'));import common131 as strict
data=strict.data;control=strict.control;save=strict.save;sha=strict.sha;write=strict.write
def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=dict(strict.verify());p.pop('codes');p['created_UTC']=datetime.datetime.now(datetime.timezone.utc).isoformat();p['variant']='Anchor-verified ambiguous-history positives; separately locked before labels/training. Prompt-level hypothesis-driven variant, not held-case injection.'
 p['probe_features']='Reuse bit-exact V131 GT-free source snapshots/probes. No feature regeneration or new candidate geometry.'
 p['positive_policy']='Both source high-score anchors uniquely own targetGT; both target crops uniquely sameGT; all KNOWN last12 source owners agree with anchor. Unknown low-cropowners remainUNKNOWN,notrelabelledsame/different. This supports anchoridentity-preservingactionlabel,notproofthat everylowcropbelongstoGT. Anyknown source-owner contradiction isnegative. Unknown/inconsistentanchorsnotpositive.'
 p['sampling']='Same32pergap/sceneand4perGT/gap. Reserve firsthalfslots for hardpositive: uncertainlowhistory OR source lastscore<.3 OR maxcropoverlap>.3; fillremainingbyfixedhash. Top2knownnegativecandidates byappearance. HardpositivealsoBCEweight3withinpositiveclass. No frame62/254ordiagnosticIDchecks inlabelpolicy.'
 p['checkpoint']='ExactlyV131naturalheld-prefixvalidationobjectiveonly; no augmentedheldprobes inloss ornormalization. Wholeheldvideoexcludedfromfitting. SameV129warmstart60extra-updatesand2226parameters/norms/strength. Separatevariantnotindependenttest; comparestrictaugmentationandno-probecontrolsaswellasV129.'
 deps=['long_gap_preservation_v131/train131.py','long_gap_preservation_v131/replay131.py','long_gap_preservation_v131/evaluate131.py'];p['dependencies']={str(ROOT/f):sha(ROOT/f) for f in deps};p['strict_feature_lock_sha256']=sha(strict.OUT/'feature_lock.json');p['collection']['hard_positive_first_fraction']=.5;p['codes']={f.name:sha(f) for f in H.glob('*.py')}
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_anchor_labels_training=True));return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h
 for f,h in p['dependencies'].items():assert sha(f)==h
 return p
