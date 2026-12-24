from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'expanded_relink_v103'));import common103 as a
save=a.save;write=a.write;sha=a.sha;module=a.module

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=a.verify();actions=json.loads((a.OUT/'external_actions.json').read_text());targets=[]
 for seq,seed in [('dancetrack0023',20261202),('dancetrack0027',20261202),('dancetrack0027',20261203)]:
  old=json.loads((a.V96.OUT/'decisions'/f'{seq}.json').read_text())['actions'];old={(r['frame'],r['new_ID']):r['old_ID'] for r in old if r['seed']==seed};new={(r['frame'],r['new_ID']):r['old_ID'] for r in actions if r['scene']==seq and r['method']==f'selected_s{seed}'};diff=[dict(frame=k[0],new_ID=k[1],V95=old.get(k),V103=new.get(k)) for k in sorted(set(old)|set(new)) if old.get(k)!=new.get(k)];targets.append(dict(sequence=seq,seed=seed,phase=f'{seq}_s{seed}',differences=diff))
 d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_plan_sha256=sha(a.OUT/'plan.json'),parent_selection_sha256=sha(a.OUT/'selection.json'),parent_model_lock_sha256=sha(a.OUT/'model_lock.json'),targets=targets,excluded=p['excluded'],scope='Read-only attribution audit of three frozen V103 regressions. No training,threshold/epoch/bias/seedselection,no0016/0020imagesGT. Already audited developmentdata,notnewindependenttest.',interventions='For EVERY original V95/V103 action difference:one-query restore to V95 choice(including no-match);forEVERY newV103accepted differing action:one-query no-match. All other frames use same frozenV103scores and causalaliasguards. Also jointly restoreall originaldifferences and forceall V95referencechoices asreproductioncontrol. If desiredreference sourcecurrentlyforbidden,doNOTbypassalias/structuralguard;logblockedrequest. Firstfreecurrentvalidforcededgepositivebound exceeds sumpositive rewards toensureone-to-one chosen; noGT incontrols orintervention design. No retroactive rewriting ofpastrows; futurealiascompetition/collisionsreplayed. These are diagnostic reference interventions,NOT a GT-free proposednewmodel and NOT deployableperformance.',analysis='Compare nativeCLEAR exact introduced/removedGTframe switchkeys,fullsequenceIDTP/IDFP/IDFN and globalidentityassignment. ConservativeGTownersofflineonly;unknownsremainunknown. Singlechanges caninteract,so doNOTsum effects as independent attribution. Linksameperson andcorrectpriorID areseparate. Allboxes/scores/orderunchanged;measure nativeFN rather than assume.',code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common104.py','replay104.py']});save(OUT/'plan.json',d);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 p=a.verify();d=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(a.OUT/'plan.json')==d['parent_plan_sha256'];assert sha(a.OUT/'selection.json')==d['parent_selection_sha256'];assert sha(a.OUT/'model_lock.json')==d['parent_model_lock_sha256']
 for f,h in d['code'].items():assert sha(H/f)==h
 return d
