from pathlib import Path
import sys,json,importlib.util,shutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';CONTROL=HERE.parent/'association_ranker_v29'
spec=importlib.util.spec_from_file_location('frozen_v29_config',CONTROL/'config.py');previous_config=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous_config)
previous=previous_config.previous
SEEDS=previous_config.SEEDS;DATA=previous_config.DATA;ROOT=previous_config.ROOT;ENCODER=previous_config.ENCODER;ARMS=previous_config.ARMS;np=previous_config.np;iou_matrix=previous_config.iou_matrix
save,write,digest,split,cache_path=previous_config.save,previous_config.write,previous_config.digest,previous_config.split,previous_config.cache_path
sys.path.insert(0,str(HERE))
def freeze():
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ['group_inventory.json','scaler.json']:
  if not(OUT/name).exists():shutil.copyfile(CONTROL/'results'/name,OUT/name)
 for name in ['groups','features','audit_groups']:
  if not(OUT/name).exists():(OUT/name).symlink_to(CONTROL/'results'/name,target_is_directory=True)
 counts={'easy_positive':0,'mixed_identity':0,'no_match':0}
 for r in json.loads((OUT/'group_inventory.json').read_text()):
  if r['phase']!='train':continue
  z=np.load(OUT/r['path']);labels=z['labels'];off=z['offsets']
  for i in range(len(off)-1):
   lab=labels[off[i]:off[i+1]];pos=bool((lab==1).any());neg=bool((lab==0).any());key='no_match' if not pos else ('mixed_identity' if neg else 'easy_positive');counts[key]+=1
 n=sum(counts.values());weights={k:n/(3*v) for k,v in counts.items()};policy=dict(counts=counts,weights=weights,formula='w(category)=N/(3*n_category);training batch mean(w*rowCE);expected objective=mean of3category means',category_priority='no positive=no_match;positive+knownnegative=mixed_identity;otherwiseeasy_positive;unknown nevernegative',training_only=True,validation_criterion_unchanged_unweighted=True,no_new_samples_no_resampling=True)
 p=OUT/'balance_policy.json'
 if p.exists():assert json.loads(p.read_text())==policy
 else:save(p,policy)
 old=json.loads((CONTROL/'results/plan.json').read_text());plan=dict(old,task='Single-factor category-balanced candidate/no-match training vs V29 uniform training',change_only='Train row loss weights equalize easy-positive,mixed-person,no-match categories;all features/data/architecture/gates/validationcriterion unchanged',balance_policy_sha256=digest(p),source_plan_sha256=digest(CONTROL/'results/plan.json'),source_groups_inventory_sha256=digest(CONTROL/'results/group_inventory.json'),source_scaler_sha256=digest(CONTROL/'results/scaler.json'),optimizer=old['optimizer']+';category-weighted TRAIN loss only;no bias/threshold/weight sweep')
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 layout=json.loads((CONTROL/'results/layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout);print('BALANCED QUERY POLICY FROZEN',counts,weights)
if __name__=='__main__':freeze()
