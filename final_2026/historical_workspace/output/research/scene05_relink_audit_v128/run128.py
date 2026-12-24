"""Single-decision interventions; diagnosis only, never a deployable GT rule."""
from pathlib import Path
import sys,json,gzip,pickle,csv,time,copy
import numpy as np,torch
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'long_gap_finetune_v127'));import common127 as parent
from model95 import load
from decoder96 import Decoder,export
SEQ='MOT17-05-FRCNN';ARMS=['V95','retention_2s','e010','e020','e030']
save=parent.save;sha=parent.sha;write=parent.write
def actions(arm,seed):
 d=json.loads((parent.OUT/'actions'/arm/f'{SEQ}.json').read_text());return {(a['frame'],a['new_ID'],a['old_ID']) for a in d['actions'] if a['seed']==seed}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=parent.verify();tasks=[];targets={};inputs=[parent.OUT/'replay'/f'{SEQ}.pkl.gz',parent.OUT/'tracking/train/metrics.csv',parent.OUT/'selection.json']
 for seed in p['seeds']:
  ss={a:actions(a,seed) for a in ARMS};changed=set.union(*ss.values())-set.intersection(*ss.values());targets[str(seed)]=sorted(changed)
  for arm in ARMS:
   tasks.append(dict(method=f'{arm}_s{seed}',arm=arm,seed=seed,block=None,control=True))
   for f,n,o in sorted(ss[arm]&changed):tasks.append(dict(method=f'{arm}_s{seed}_block_f{f}_n{n}_o{o}',arm=arm,seed=seed,block=[f,n,o],control=False))
   inputs.extend([parent.OUT/'actions'/arm/f'{SEQ}.json',parent.OUT/'tracking/train/MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{SEQ}.txt'])
   inputs.append(Path(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==SEQ)) if arm in ['V95','retention_2s'] else parent.OUT/'models'/f's{seed}'/SEQ/f'{arm}.pt')
 plan=dict(scene=SEQ,frames=p['train_end'][SEQ],seeds=p['seeds'],primary_seed=p['primary_seed'],arms=ARMS,biases=p['biases'],tasks=tasks,changed_actions=targets,
  goal='Explain Scene05 IDF1 declines. All single changed re-link interventions on V95,2s-only,E10,E20,E30 across all3seeds. E30 is original validation-loss winner; E10/E20 diagnostic milestones only. No retraining, thresholds, checkpoint selection or promotion, even if any blocked result improves.',
  intervention='At exactly(frame,new_raw_ID,old_raw_ID), mask that one edge before original global assignment. Keep all original candidate/query tensors, scores and order; allow alternate assignment and later alias/collision effects naturally. Replay292frames causally with an independent Decoder pertrial. Rawtracker/detector/memory unchanged; no GT in prediction. A removed action is blocked in the method which actually executed it, not inserted into the other method.',
  targets='Perseed union minus intersection of actual action sets among5arms, then block each differing executed edge once in each arm. Stable common actions not targeted. Exhaustive within this declared set; no outcome-driven combinations or target additions.',
  evaluation='Native whole292frame IDF1/HOTA/IDSW/FN/FP/Frag. Baseline predictions/metrics exactV127 controls. Every intervention prefix before itsframe exactitsowncontrol; target action absent; all rawgeometry preserved. Compare with ownarm,stockV95 and2s-only; fixed other scenes could be recombined but Scene05 is primary.',
  scope='Repeated development diagnostic on originalMOT17-05prefix1..292only, NOT independent test or modelselection. No0016/0020or anyDanceTrack/otherprotectedimages/GT/inference. Blockkeys are offline interventions,not a deployable rule.',
  input_hashes={str(f):sha(f) for f in set(inputs)},codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',plan);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_counterfactual_prediction=True));return plan
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['input_hashes'].items():assert sha(f)==h
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p
def blocked(qs,block,f):
 if block is None or f!=block[0]:return qs,0
 out=[];count=0
 for q in qs:
  if q['new_ID']!=block[1]:out.append(q);continue
  candidates=[];al=q['allowed'].copy()
  for j,r in enumerate(q['candidates']):
   if r['old_ID']==block[2]:r=dict(r,allowed=False);al[j]=False;count+=1
   candidates.append(r)
  out.append(dict(q,candidates=candidates,allowed=al))
 return out,count
def main():
 p=freeze();assert not (OUT/'prediction_started.json').exists();save(OUT/'prediction_started.json',dict(GT_runtime=False,diagnostic_only=True));torch.set_num_threads(1);torch.set_num_interop_threads(1)
 records=[r for r in parent.records(SEQ) if r['frame']<=p['frames']];nets={};files=[];checks=[];clock=time.perf_counter();control_outputs={};all_actions={}
 for task in p['tasks']:
  arm,s=task['arm'],task['seed'];key=arm,s
  if key not in nets:
   cp=Path(next(r['path'] for r in parent.verify()['models'] if r['seed']==s and r['scene']==SEQ)) if arm in ['V95','retention_2s'] else parent.OUT/'models'/f's{s}'/SEQ/f'{arm}.pt';nets[key]=load(cp)[0]
  dec=Decoder({s:nets[key]},{s:p['biases'][str(s)]});rows=[];outputs=[];maskcount=0
  for fr in records:
   qs=fr['stock' if arm=='V95' else 'extended'];qq,n=blocked(qs,task['block'],fr['frame']);maskcount+=n;rr=dec.apply(fr['frame'],fr['outputs'],qq)[s];outputs.append(rr);rows.extend(export(rr))
   if not task['control'] and fr['frame']<task['block'][0]:assert np.array_equal(rr,control_outputs[key][fr['frame']-1])
  if task['control']:
   ref=np.loadtxt(parent.OUT/'tracking/train/MOT17/trackers'/task['method']/'data'/f'{SEQ}.txt',delimiter=',',ndmin=2);assert np.array_equal(np.array(rows),ref);control_outputs[key]=outputs
   assert {(a['frame'],a['new_ID'],a['old_ID']) for a in dec.actions}==actions(arm,s)
  else:
   assert maskcount==1 and tuple(task['block']) not in {(a['frame'],a['new_ID'],a['old_ID']) for a in dec.actions}
   assert all(np.array_equal(fr['stock' if arm=='V95' else 'extended'][i]['allowed'],q['allowed']) for fr in records for i,q in enumerate(fr['stock' if arm=='V95' else 'extended']))
  path=OUT/'tracking/audit/MOT17/trackers'/task['method']/'data'/f'{SEQ}.txt';path.parent.mkdir(parents=True,exist_ok=True)
  with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
  save(path.with_suffix('.json'),dict(prediction_sha256=sha(path),GT_runtime=False,raw_geometry_preserved=True));files.append(dict(path=str(path),sha256=sha(path)))
  all_actions[task['method']]=dict(actions=dec.actions,collisions=dec.collisions,decisions=dec.decisions);checks.append(dict(method=task['method'],original_control_exact=task['control'],preintervention_outputs_exact=True,masked_edges=maskcount,target_not_executed=not task['control']))
  print('REPLAY',task['method'],'actions',len(dec.actions),flush=True)
 save(OUT/'actions.json',all_actions);save(OUT/'methods.json',[x['method'] for x in p['tasks']]);save(OUT/'prediction_lock.json',dict(files=files,checks=checks,GT_runtime=False,seconds=time.perf_counter()-clock));verify()
if __name__=='__main__':main()
