from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'extra_IDSW_audit_v94'));import common94 as a
save=a.save;write=a.write;sha=a.sha;module=a.module

def freeze():
 if (OUT/'data_plan.json').exists():return verify()
 q=a.verify();d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),objective='Training-only lost-ID/new-confirmation pairs and hard negatives, learned candidate/no-match re-linking; frozen V82 box-preserving ID output layer.',excluded=['dancetrack0016','dancetrack0020'],scenes=q['scenes'],train_end=q['train_end'],prefix_end=q['prefix_end'],cache=q['cache'],traces=q['traces'],prefix_matches=q['prefix_matches'],prefix_matches_sha256=q['prefix_matches_sha256'],V94_plan_sha256=sha(a.OUT/'plan.json'),collection='Natural first-confirmation events only, two consecutive high observations, no future observations. Include all older retained confirmed sources within original TTL; do NOT cosine/IoU/topK filter before network. Source occupied, temporal overlap, or insufficient high memory are explicit action-ineligible hard negatives. GT safe-link positive requires target two crops uniquely same GT, source last2high crops uniquely sameGT, no known contradictory source observation since those memories, and source equals last nativeGT-assigned ID BEFORE new birth. Distinct-person and wrong-identity/occupied links are negatives; uncertain crop ownership remains unknown. No-match CE only if eligible labels complete, or positive known; never invent missing-positive negatives from unknown candidates.',inference='GT-free features only from frozen OSNet EMA/last high/current two crops, motion prediction and past tracking metadata. No topK/appearance floor; action eligibility forbids concurrent/overlapping identities and requires2high memory samples. Only output IDs can change; never delete boxes/changeV82states. Global one-to-one source choice with no-match and collision guard.',no_neural_or_threshold_selection_on_internal=True,code={x.name:sha(x) for x in H.glob('*.py') if x.name in ['common95.py','features95.py','collect95.py']})
 save(OUT/'data_plan.json',d);save(OUT/'data_lock_plan.json',dict(sha256=sha(OUT/'data_plan.json'),before_collection=True));return d

def verify():
 p=json.loads((OUT/'data_plan.json').read_text());a.verify();assert sha(OUT/'data_plan.json')==json.loads((OUT/'data_lock_plan.json').read_text())['sha256'];assert sha(a.OUT/'plan.json')==p['V94_plan_sha256'];assert sha(p['prefix_matches'])==p['prefix_matches_sha256']
 for f,h in p['code'].items():assert sha(H/f)==h
 assert all('dancetrack' not in x['path'].lower() for x in p['cache']);return p

def inputs():return a.a.inputs()
def load_scene(seq,limit):
 from pilot94 import load_scene as load
 return load(seq,limit)
