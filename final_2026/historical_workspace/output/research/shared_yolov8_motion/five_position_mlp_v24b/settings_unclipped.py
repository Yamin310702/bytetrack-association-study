from pathlib import Path
import sys,json,shutil
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'five_position_mlp_v24';OUT=HERE/'results';sys.path.insert(0,str(SOURCE))
import settings_five as previous
SEEDS=previous.SEEDS;GAPS=previous.GAPS;DATA=previous.DATA;ROOT=previous.ROOT;V22=previous.V22;np=previous.np;Tracker=previous.Tracker;iou_matrix=previous.iou_matrix
save,write,digest,split,cache_path=previous.save,previous.write,previous.digest,previous.split,previous.cache_path

def setup():
    OUT.mkdir(parents=True,exist_ok=True);plan0=json.loads((previous.OUT/'plan.json').read_text());plan=dict(plan0,input=plan0['input'].replace(';clamp standardized inputs[-10,10]',';no standardized-input clipping'),task='Matched input-normalization diagnostic extension:remove standardized-input clipping only',input_policy='Same five observed positions/times,scaler,data,architecture1666,initialization,LR,early-stop;no standardized-input clipping in train or inference.',reason='After original validation prediction audit:clipping hits335/67527training and1147/8407validation examples. This extension is motivated by validation,not evaluation;report both arms,not a claimed independent test.',original_plan_sha256=digest(previous.OUT/'plan.json'),source_inventory_sha256=digest(previous.OUT/'data_inventory.json'),source_scaler_sha256=digest(previous.OUT/'scaler.json'))
    file=OUT/'plan.json'
    if file.exists():assert json.loads(file.read_text())==plan
    else:save(file,plan)
    for name in ['data_inventory.json','scaler.json','layout.json']:
        target=OUT/name
        if not target.exists():shutil.copyfile(previous.OUT/name,target)
    if not(OUT/'data').exists():(OUT/'data').symlink_to(previous.OUT/'data',target_is_directory=True)
    print('UNCLIPPED MATCHED EXTENSION SET UP')
if __name__=='__main__':setup()
