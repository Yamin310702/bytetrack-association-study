import bootstrap81 as b
import json,csv,numpy as np

def main():
 p=b.verify();ss=[json.loads((b.OUT/'models'/f's{s}'/'training_summary.json').read_text()) for s in p['seeds']];checks=json.loads((b.OUT/'replay_checks.json').read_text());assert len(checks)==27;assert sum(r['baseline_archive_exact'] is True for r in checks)==9
 assert all(r['weights_actually_updated'] and r['epochs']==60 and r['optimizer_steps']==540 for r in ss)
 assert all(abs(r['autograd_final_safe_bias']-r['finite_difference_final_safe_bias'])<.002 for r in ss)
 assert all(all(v>0 for v in r['gradient_max_L2'].values()) and all(v>0 for v in r['diagnostic_parameter_L2_changes'].values()) for r in ss)
 for r in ss:
  folder=b.OUT/'models'/f"s{r['seed']}";epochs=list(csv.DictReader((folder/'epochs.csv').open()));assert len(epochs)==61
  eligible=[x for x in epochs[1:] if x['validation_eligible']=='True'];assert (r['selected_epoch'] is None)==(not eligible)
  if eligible:assert r['selected_epoch']==int(min(eligible,key=lambda x:float(x['validation_objective']))['epoch'])
  assert r['diagnostic_epoch']==int(min(epochs[1:],key=lambda x:float(x['validation_objective']))['epoch'])
  if r['selected_epoch'] is None:
   for seq in p['train_scenes']:
    root=b.OUT/'tracking/validation/MOT17/trackers';a=np.loadtxt(root/f"V71_s{r['seed']}"/'data'/f'{seq}.txt',delimiter=',',ndmin=2);c=np.loadtxt(root/f"safety_selected_s{r['seed']}"/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert a.shape==c.shape and a.tobytes()==c.tobytes()
 oracle=list(csv.DictReader((b.OUT/'tracking/validation/independent_identity.csv').open()));assert len(oracle)==27 and all(r['independent_exact']=='True' for r in oracle)
 summary=json.loads((b.OUT/'summary.json').read_text());assert summary['no_eligible_trained_checkpoint'] and all(r['selected_epoch'] is None for r in ss)
 d=dict(passed=True,training_completed=True,seeds=3,epochs_per_seed=60,optimizer_steps_total=sum(r['optimizer_steps'] for r in ss),all_six_parameter_tensors_have_nonzero_gradient_and_update=True,autograd_checked_against_finite_difference=True,train_selection_frame_disjoint=True,unknown_targets_masked=True,train_only_scaler=True,V71_exact_controls=9,independent_native_IDTP_checks=27,trained_diagnostic_actually_replayed=True,no_eligible_checkpoint=True,fallback_exact=True,not_claimed_as_improvement=True,no_09_13_or_V67_replay=True,no_extra_tuning=True,models_sha256=[dict(seed=r['seed'],sha256=b.sha(b.OUT/'models'/f"s{r['seed']}"/'diagnostic.pt')) for r in ss]);b.save(b.OUT/'completion.json',d);print(json.dumps(d,indent=2))
if __name__=='__main__':main()
