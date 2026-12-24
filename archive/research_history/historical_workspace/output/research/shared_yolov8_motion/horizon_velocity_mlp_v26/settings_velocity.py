from pathlib import Path
import sys,json,shutil
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'five_position_mlp_v24';OUT=HERE/'results';sys.path.insert(0,str(SOURCE))
import settings_five as previous
SEEDS=previous.SEEDS;GAPS=previous.GAPS;DATA=previous.DATA;ROOT=previous.ROOT;V22=previous.V22;np=previous.np;Tracker=previous.Tracker;iou_matrix=previous.iou_matrix
save,write,digest,split,cache_path=previous.save,previous.write,previous.digest,previous.split,previous.cache_path

def setup():
 OUT.mkdir(parents=True,exist_ok=True);old=json.loads((previous.OUT/'plan.json').read_text());plan=dict(old,task='Matched output-factorization experiment: horizon times learned normalized velocity',output='normalized displacement = raw query horizon_seconds * MLP(standardized clipped input16); centre=last centre+sourceWH*displacement',architecture='Linear16→32 ReLU→32 ReLU→2,1666parameters; same initial weights as direct displacement control',motivation='Prespecified V25 diagnosis plan;large validation long-horizon error;no promise of improvement',original_plan_sha256=digest(previous.OUT/'plan.json'),source_inventory_sha256=digest(previous.OUT/'data_inventory.json'),source_scaler_sha256=digest(previous.OUT/'scaler.json'),change_only='Multiply network output by raw horizon_seconds;keep clipped standardized inputs and original displacement loss',evaluation_scope='Previously examined development scenes;not pristine held-out test;reportallseeds and no evaluation tuning')
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 for name in ['data_inventory.json','scaler.json']:
  if not(OUT/name).exists():shutil.copyfile(previous.OUT/name,OUT/name)
 layout=json.loads((previous.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
 if not(OUT/'data').exists():(OUT/'data').symlink_to(previous.OUT/'data',target_is_directory=True)
if __name__=='__main__':setup();print('V26 MATCHED PLAN FROZEN')
