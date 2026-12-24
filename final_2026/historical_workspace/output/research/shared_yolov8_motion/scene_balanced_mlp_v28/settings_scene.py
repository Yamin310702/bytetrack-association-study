from pathlib import Path
import sys,json,shutil
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'five_position_mlp_v24';OUT=HERE/'results';sys.path.insert(0,str(SOURCE))
import settings_five as previous
SEEDS=previous.SEEDS;GAPS=previous.GAPS;DATA=previous.DATA;ROOT=previous.ROOT;V22=previous.V22;np=previous.np;Tracker=previous.Tracker;iou_matrix=previous.iou_matrix
save,write,digest,split,cache_path=previous.save,previous.write,previous.digest,previous.split,previous.cache_path

def setup():
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ['data_inventory.json','scaler.json']:
  if not(OUT/name).exists():shutil.copyfile(previous.OUT/name,OUT/name)
 if not(OUT/'data').exists():(OUT/'data').symlink_to(previous.OUT/'data',target_is_directory=True)
 rows=[r for r in json.loads((OUT/'data_inventory.json').read_text()) if r['phase']=='train'];n=sum(r['examples'] for r in rows);weights={r['scene']:n/(len(rows)*r['examples']) for r in rows};policy=dict(counts={r['scene']:r['examples'] for r in rows},weights=weights,formula='w(scene)=N/(3*n_scene);global mean sample weight1;batch loss=mean(w_i*SmoothL1_i);expected objective=mean of 3 per-scene losses',train_only=True,scenes_equal_objective_mass=True,validation_loss_unchanged_unweighted=True,no_gap_weights=True,no_resampling_or_new_examples=True)
 p=OUT/'scene_weights.json'
 if p.exists():assert json.loads(p.read_text())==policy
 else:save(p,policy)
 old=json.loads((previous.OUT/'plan.json').read_text());plan=dict(old,task='Single-factor scene-balanced training of original direct-displacement MLP',change_only='Training loss weighted by inverse scene example count;validation unweighted SmoothL1 and all other protocol unchanged',scene_weights_sha256=digest(p),original_plan_sha256=digest(previous.OUT/'plan.json'),motivation='V25 train imbalance diagnosis;scene04 73.9% examples;separate test,not combined with failed gap weighting or velocity factorization',selection='Original unweighted validation SmoothL1;patience12 max80 min_delta1e-6;all3seeds;no tracking/evaluation tuning')
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 layout=json.loads((previous.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout);print('SCENE POLICY FROZEN',weights)
if __name__=='__main__':setup()
