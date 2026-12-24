"""Post-hoc reproducibility extraction, not new model/checkpoint selection.
Repeat exact seeded training to save actual trained states absent from reject-all best.pt.
Every epoch must match archived history exactly; no tracking of diagnostic weights.
"""
import sys,json,pickle,csv
import numpy.core.numeric as nn,numpy.core.multiarray as nm
sys.modules['numpy._core.numeric']=nn;sys.modules['numpy._core.multiarray']=nm
import boot as b
import torch,numpy as np,collections
class Captured(Exception):pass
def main():
 p=b.verify();original_hashes={s:b.sha(b.OUT/'models'/f's{s}'/'best.pt') for s in p['seeds']};entry=b.module('v76_frozen_training_diagnostic',b.HERE/'train.py');summary=[]
 b.save(b.OUT/'training_diagnostic_protocol.json',dict(source_sha256=b.sha(__file__),training_source_sha256=b.sha(b.HERE/'train.py'),purpose='Extract real trained states by exact reproducibility replay, no new continuation or selection.',diagnostic_only=True,no09_13_orV67_tracking_of_diagnostic_weights=True))
 for seed in p['seeds']:
  held={};target=entry.main.__code__;folder=b.OUT/'training_diagnostics'/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  def trace(frame,event,arg):
   if frame.f_code is not target:return None
   if event=='line' and frame.f_lineno==23:
    loc=frame.f_locals;v=loc['v'];epoch=loc['epoch']
    if 'objective' not in held or v['objective']<held['objective']:
     held.update(objective=v['objective'],epoch=epoch,state={k:t.detach().clone() for k,t in loc['m'].state_dict().items()},measure=dict(v))
   if event=='line' and frame.f_lineno==25:
    loc=frame.f_locals;archived=b.read(b.OUT/'models'/f's{seed}'/'epochs.csv');hist=loc['hist'];assert len(archived)==len(hist)==61
    for a,h in zip(archived,hist):
     for k,v in h.items():assert a[k]==('' if v is None else str(v)),(seed,k,a[k],v)
    held.update(last_state={k:t.detach().clone() for k,t in loc['m'].state_dict().items()},mean=loc['mean'],std=loc['std'],validation_rows=loc['va'],vx=loc['vx'].clone(),vy=loc['vy'].clone(),oldgate=loc['oldgate'].clone(),executed_updates=loc['updates']);raise Captured()
   return trace
  sys.settrace(trace)
  try:entry.main(seed)
  except Captured:pass
  finally:sys.settrace(None)
  assert 'last_state' in held
  for name,state,epoch in [('diagnostic_min_validation_loss',held['state'],held['epoch']),('trained_epoch60',held['last_state'],60)]:torch.save(dict(state_dict=state,mean=held['mean'],std=held['std'],seed=seed,epoch=epoch,diagnostic_only=True,not_selected_for_tracking=True,exact_repeat_of_original_run=True),folder/f'{name}.pt')
  model=entry.RecoveryMLP(held['mean'],held['std']);model.load_state_dict(held['state']);model.eval();rows=[]
  with torch.no_grad():scores=model(held['vx']).sigmoid().numpy()
  for (case,label),score,gate in zip(held['validation_rows'],scores,held['oldgate'].tolist()):
   accepted=bool(score[0]>=.8 and score[1]<=.2);rows.append(dict(case=case['case'],data_seed=case['seed'],sequence=case['sequence'],frame=case['frame'],category=label.get('category','original_V74'),safe_label=label['safe_label'],risk_label=label['risk_label'],safe_score=float(score[0]),risk_score=float(score[1]),accepted=accepted,V74_singleton_gate=gate,joint_accepted=accepted and gate))
  b.write(folder/'validation_predictions.csv',rows);unsafe=[r for r in rows if r['accepted'] and r['safe_label']==0];joint=[r for r in unsafe if r['joint_accepted']];r=dict(seed=seed,diagnostic_min_BCE_epoch=held['epoch'],measure=held['measure'],unsafe_accepted_by_category=dict(collections.Counter(r['category'] for r in unsafe)),joint_unsafe_by_category=dict(collections.Counter(r['category'] for r in joint)),all61epoch_history_exact=True,original_selected_weights_unchanged=b.sha(b.OUT/'models'/f's{seed}'/'best.pt')==original_hashes[seed],executed_updates=held['executed_updates'],diagnostic_weights_not_tracking_evaluated=True);assert r['original_selected_weights_unchanged'];b.save(folder/'summary.json',r);summary.append(r);print('EXTRACTED',seed,r,flush=True)
 b.save(b.OUT/'training_diagnostic_summary.json',summary);b.verify()
if __name__=='__main__':main()
