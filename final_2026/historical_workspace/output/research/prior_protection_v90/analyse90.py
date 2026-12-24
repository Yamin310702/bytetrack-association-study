import common90 as c
import json,csv,pickle,collections
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();rr=read(c.OUT/'tracking/internal/combined_metrics.csv');by={x['variant']:x for x in rr};comparisons=[]
 for s in p['seeds']:
  for variant in p['variants']:
   name=f'{variant}_s{s}';r=by[name]
   for ref in ['V82',f'V88_s{s}']:
    comparisons.append(dict(candidate=name,reference=ref,**{'delta_'+k:float(r[k])-float(by[ref][k]) for k in ['IDSW','FN','FP','Frag','IDF1','HOTA']}))
 c.write(c.OUT/'comparisons.csv',comparisons);v=json.loads((c.OUT/'verification.json').read_text());training=read(c.OUT/'training_verification.csv');original=[]
 for s in p['seeds']:
  old=json.loads((c.a.OUT/'models/joint'/f's{s}/summary.json').read_text());original.append(dict(seed=s,epoch=old['selected_epoch'],internal_objective=old['selected_internal_metrics']['selection_objective']))
 c.save(c.OUT/'analysis.json',dict(metrics=rr,comparisons=comparisons,training=training,V88_training_reference=original,scale=v['scale_train_only'],protected_train_pairs=v['protected_train_pairs'],protected_selection_pairs=v['protected_selection_pairs'],calibration_zero_methods=[r['method'] for r in training if r['residual_disabled']=='True'],scope='Internal prefix selection segments, 419frames. Same data used for epoch/scale calibration. No suffix/external test or model promotion. Not comparable to prior72-IDSW suffix baseline. All seeds reported; no bestseed selection.',sign_constraint_not_assignment_guarantee=True,V82_retained=True));print(json.dumps(dict(metrics=rr,training=training),indent=2))
if __name__=='__main__':main()
