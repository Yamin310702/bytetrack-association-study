from pathlib import Path
import sys,json,shutil,importlib.util
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';CONTROL=HERE.parent/'association_ranker_v29';BALANCED=HERE.parent/'association_balanced_v30'
spec=importlib.util.spec_from_file_location('v31_source_config',CONTROL/'config.py');source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
previous=source.previous;SEEDS=source.SEEDS;DATA=source.DATA;ROOT=source.ROOT;ENCODER=source.ENCODER;ARMS=source.ARMS;np=source.np;iou_matrix=source.iou_matrix
save,write,digest,split,cache_path=source.save,source.write,source.digest,source.split,source.cache_path
EPOCH_SAMPLES=18424
sys.path.insert(0,str(HERE))
def freeze():
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ['scaler.json']:
  if not(OUT/name).exists():shutil.copyfile(CONTROL/'results'/name,OUT/name)
 for name in ['groups','features','audit_groups']:
  if not(OUT/name).exists():(OUT/name).symlink_to(CONTROL/'results'/name,target_is_directory=True)
 old=json.loads((CONTROL/'results/plan.json').read_text());generators=[dict(name=name,path=str(root/'results/models/s20261201/best.pt'),sha256=digest(root/'results/models/s20261201/best.pt')) for name,root in [('Uniform',CONTROL),('Balanced',BALANCED)]]
 plan=dict(old,task='Training-only rollout-state expansion followed by uniform-loss matched-budget association learning',generators=generators,
 source_rule='Original-identity anchor from first pair of consecutive unique same GT owners in past observed history;latest high gallery owner must still match anchor;current source GT must exist. Raw snapshots captured without GT;offline labelling only after frame update.',
 extra_queries='Only GT-verifiable no-match,mixed-candidate,wrong-person choice,uncovered missed-positive,or contaminated recent history;exclude missed-positive queries when another consistent track already correctly covers person;deduplicate against original groups and across generators by scene/frame/sourceID/stage+feature/label bytes ignoring local track number.',
 labels='Unique marked-person owners only;unknown masked,nevernegative;no-match onlyifALL gate candidates known and none source person. Gallery no longer anchor or original person unidentifiable => diagnostic only,not contradictory supervised target.',
 data_scope='Same train scenes04/05/11 first halves1393frames;new rollout states only,NO new images/identities;no validation/evaluation queries added.',
 budget='Uniform CE with ORIGINAL scaler/architecture/optimizer/gates/validationcriterion;sample18424rows without replacement from expanded pool per epoch;144updates per epoch,max60epochs same V29 maximum8640updates;patience8,min_delta1e-6;all3seeds;no hard-category weights or threshold sweep',
 original_inventory_sha256=digest(CONTROL/'results/group_inventory.json'),source_scaler_sha256=digest(CONTROL/'results/scaler.json'))
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 layout=json.loads((CONTROL/'results/layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
if __name__=='__main__':freeze();print('TRAIN-ONLY ROLLOUT DATA PLAN FROZEN')
