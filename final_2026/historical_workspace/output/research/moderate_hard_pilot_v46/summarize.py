import common as c
import json,csv,statistics
import torch
p=c.verify();rows=list(csv.DictReader((c.OUT/'means.csv').open()));old=c.Path(p['prior_pilot']);controls=[]
for seed in p['seeds']:
 for role in ['best.pt','final.pt']:
  a=torch.load(c.OUT/'models/old_control'/f's{seed}'/role,map_location='cpu',weights_only=False)['state_dict'];b=torch.load(old/'models/old_control'/f's{seed}'/role,map_location='cpu',weights_only=False)['state_dict'];assert all(torch.equal(v,b[k]) for k,v in a.items());controls.append(dict(seed=seed,checkpoint=role,tensors_identical_to_V45=True))
def get(arm,role,key):return float(next(r[key] for r in rows if r['sequence']=='COMBINED_SEQ' and r['arm']==arm and r['role']==role))
keys=['IDF1','HOTA','FP','FN','IDSW','Frag'];final={k:get('real_hard','final_diagnostic',k) for k in keys};delta_original={k:final[k]-get('V31','reference',k) for k in keys};delta_control={k:final[k]-get('old_control','final_diagnostic',k) for k in keys};c.save(c.OUT/'conclusion.json',dict(experiment_complete=True,new_data_mass=202/20224,new_draws_per_epoch=202,new_unique_contexts=32,presentations_each6or7_per_epoch=True,selected_epochs=[json.loads((c.OUT/'models/real_hard'/f's{s}/summary.json').read_text())['best_epoch'] for s in p['seeds']],final_diagnostic_mean=final,final_minus_original=delta_original,final_minus_control=delta_control,tracking_gain_is_small_diagnostic_only=True,validated_checkpoint_improvement=False,controls_tensor_exact_previous=controls,independent_test=False))
curves={}
for tag,root,arm in [('control',c.OUT,'old_control'),('small',old,'real_hard'),('moderate',c.OUT,'real_hard')]:
 rr=[list(csv.DictReader((root/'models'/arm/f's{s}/epochs.csv').open())) for s in p['seeds']];curves[tag]={k:[statistics.mean(float(x[i][k]) for x in rr) for i in range(11)] for k in ['validation_CE','mined_training_CE']}
c.save(c.OUT/'presentation_data.json',dict(curves=curves,results=rows,conclusion=json.loads((c.OUT/'conclusion.json').read_text())));print('MODERATE SUMMARY',json.dumps(delta_original),flush=True)
