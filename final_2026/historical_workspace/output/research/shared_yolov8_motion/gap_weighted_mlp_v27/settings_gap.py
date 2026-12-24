from pathlib import Path
import sys,json,shutil,collections
HERE=Path(__file__).resolve().parent;CONTROL=HERE.parent/'horizon_velocity_mlp_v26';SOURCE=HERE.parent/'five_position_mlp_v24';OUT=HERE/'results';sys.path.insert(0,str(CONTROL));sys.path.insert(0,str(SOURCE))
import settings_five as previous
SEEDS=previous.SEEDS;GAPS=previous.GAPS;DATA=previous.DATA;ROOT=previous.ROOT;V22=previous.V22;np=previous.np;Tracker=previous.Tracker;iou_matrix=previous.iou_matrix
save,write,digest,split,cache_path=previous.save,previous.write,previous.digest,previous.split,previous.cache_path

def setup():
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ['data_inventory.json','scaler.json']:
  if not (OUT/name).exists():shutil.copyfile(previous.OUT/name,OUT/name)
 if not(OUT/'data').exists():(OUT/'data').symlink_to(previous.OUT/'data',target_is_directory=True)
 layout=json.loads((previous.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
 if not(OUT/'gap_weights.json').exists():
  counts=collections.Counter();rows=[];cache_hashes={}
  for scene,info in split('train').items():
   z=np.load(cache_path('train',scene));cache_hashes[scene]=digest(cache_path('train',scene));t=Tracker(info['fps'],0,None);cc=collections.Counter()
   for f in range(1,info['validation_frames']+1):
    for tr in t.tracks:
     if tr.confirmed and len(tr.history)>=5 and 1<=f-tr.last_seen<=8:cc[f-tr.last_seen]+=1
    b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]];t.update(b,np.zeros((len(b),64),np.float32))
   counts.update(cc)
   rows.extend(dict(scene=scene,gap=g,queries=cc[g],frames=info['validation_frames']) for g in range(1,9))
  write(OUT/'training_gap_counts.csv',rows);inventory=json.loads((OUT/'data_inventory.json').read_text());sample=collections.Counter()
  for r in inventory:
   if r['phase']=='train':
    z=np.load(OUT/r['path']);sample.update(map(int,z['meta'][:,4]))
  supported=sum(counts[g] for g in GAPS);n=sum(sample.values());weights={str(g):(counts[g]/supported)/(sample[g]/n) for g in GAPS};assert all(w>0 for w in weights.values());assert abs(sum(weights[str(g)]*sample[g]/n for g in GAPS)-1)<1e-12
  save(OUT/'gap_weights.json',dict(reference='GT-free fixed KF-only rollout on TRAIN scenes04/05/11 only, before each frame update;confirmed>=5observations,elapsed1..8',all_elapsed_counts={str(g):counts[g] for g in range(1,9)},supported_horizons=GAPS,training_examples_per_horizon={str(g):sample[g] for g in GAPS},supported_query_fraction=supported/sum(counts.values()),weights=weights,formula='w(g)=P_train_reference(g | g in1,2,4,8)/P_training_examples(g);mean training weight=1',unsupported='gaps3,5,6,7 have no supervised examples in existing data;excluded from target distribution and not newly trained',GT_used_for_exposure=False,validation_evaluation_used_for_weights=False,training_cache_sha256=cache_hashes))
 old=json.loads((CONTROL/'results/plan.json').read_text());plan=dict(old,task='Train-only gap-weighted horizon-velocity MLP matched ablation',change_only='Use frozen training-reference frequency weighted displacement SmoothL1 for gradient loss and validation early stopping;everything else same V26',gap_weights_sha256=digest(OUT/'gap_weights.json'),control_plan_sha256=digest(CONTROL/'results/plan.json'),loss='mean of coordinate SmoothL1 per sample, weighted sum / sum weights per batch;same frozen weights for validation criterion',selection='weighted validation SmoothL1 only;min_delta1e-6 patience12,max80;epoch0 eligible;all3seeds reported;no tracking/evaluation selection',weight_scope='Only train scenes,GT-free KF exposure;conditional on existing supervised horizons1,2,4,8;no new data',evaluation_scope='Previously inspected development scenes;not pristine independent test')
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:save(p,plan)
 print('TRAIN GAP WEIGHTS FROZEN',json.loads((OUT/'gap_weights.json').read_text())['weights'])
if __name__=='__main__':setup()
