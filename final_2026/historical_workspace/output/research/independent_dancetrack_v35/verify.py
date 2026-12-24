from pathlib import Path
import json,csv,hashlib,datetime
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PREV=HERE.parent/'independent_dancetrack_v34'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 plan=json.loads((OUT/'holdout_plan.json').read_text());lock=json.loads((OUT/'freeze_lock.json').read_text());assert sha(OUT/'holdout_plan.json')==lock['plan_sha256'];assert sha(OUT/'selected_seqmap.txt')==lock['selected_seqmap_sha256'];assert sha(PREV/'results/metrics.csv')==plan['previous_metrics_sha256'];assert sha(PREV/'results/holdout_plan.json')==plan['parent_plan_sha256']
 for item in plan['models']+plan['components']:assert sha(item['path'])==item['sha256']
 for p,h in plan['source_code_sha256'].items():assert sha(p)==h
 for p,h in json.loads((OUT/'execution_source_lock.json').read_text())['source_sha256'].items():assert sha(p)==h
 ready=json.loads((OUT/'readiness.json').read_text());seqs=ready['sequences'];methods=json.loads((OUT/'methods.json').read_text());assert len(methods)==8;checks=[]
 for s in seqs:
  seq=s['sequence'];z=np.load(OUT/'cache'/f'{seq}.npz');o=z['offsets'];b=z['boxes'];v=z['reid'];assert len(o)==s['frames']+1 and o[0]==0 and o[-1]==len(b)==len(v);assert (np.diff(o)>=0).all() and np.isfinite(b).all() and np.isfinite(v).all();assert ((b[:,4]>=.1)&(b[:,4]<=1)).all() and (b[:,2:4]>b[:,:2]).all();norm=np.linalg.norm(v,axis=1);assert np.allclose(norm[norm>0],1,atol=1e-5)
  gt=Path(plan['local_dataset_root'])/'val'/seq/'gt/gt.txt';assert sha(gt)==s['GT_sha256']
  for m in methods:
   p=OUT/'trackers'/m['method']/'data'/f'{seq}.txt';meta=json.loads(p.with_suffix('.json').read_text());assert sha(p)==meta['prediction_sha256'];assert sha(OUT/'cache'/f'{seq}.npz')==meta['cache_sha256'];assert meta['GT_used'] is False
   inventory=list(csv.DictReader(p.with_suffix('.frames.csv').open()));assert [int(q['frame']) for q in inventory]==list(range(1,s['frames']+1));assert sum(int(q['outputs']) for q in inventory)==meta['outputs'];seen=set()
   with p.open() as f:
    for row in csv.reader(f):
     ff,identity=map(float,row[:2]);assert ff.is_integer() and identity.is_integer() and 1<=ff<=s['frames'];key=(int(ff),int(identity));assert key not in seen;seen.add(key);assert float(row[4])>0 and float(row[5])>0
   checks.append(dict(sequence=seq,method=m['method'],frames=s['frames'],prediction_hash_verified=True,full_frame_inventory=True,unique_frame_track_IDs=True))
 oracle=list(csv.DictReader((OUT/'identity_oracle.csv').open()));assert len(oracle)==152 and all(r['independent_identity_exact']=='True' for r in oracle)
 assert {p.name for p in (Path(plan['local_dataset_root'])/'val').iterdir() if p.is_dir()}==set(plan['selected_sequences']);assert len(plan['reserve_sequences'])==0
 evaluated=set(plan['selected_sequences']+plan['previously_evaluated_sequences']);unextracted=all(not (Path(plan['local_dataset_root'])/'val'/seq).exists() and not (Path(json.loads((PREV/'results/holdout_plan.json').read_text())['local_dataset_root'])/'val'/seq).exists() for seq in plan['reserve_sequences']);assert unextracted
 value=dict(model_source_plan_locks_intact=True,previous_results_unchanged=True,all152_identity_oracles_pass=True,full_frame_and_cache_checks_pass=True,unused_publicvalidation_reserve_remaining=0,frames_per_method=sum(s['frames'] for s in seqs),GT_boxes=sum(s['GT_rows'] for s in seqs),tracker_frame_steps=len(methods)*sum(s['frames'] for s in seqs),checks=checks)
 pooled=list(csv.DictReader((OUT/'all25/identity_oracle.csv').open()));assert len(pooled)==200 and all(r['independent_identity_exact']=='True' for r in pooled);value['all200_secondary_identity_oracles_pass']=True
 (OUT/'final_verification.json').write_text(json.dumps(value,indent=2));(OUT/'research_status.json').write_text(json.dumps(dict(updated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset='DanceTrack publicvalidation',batch=3,selected_sequences=plan['selected_sequences'],data_ready=True,inference_complete=True,evaluation_complete=True,training=False,tuning=False,all8predeclaredarms_reported=True,reserve_sequences_remaining=0),indent=2))
 manifest=dict(files=[dict(path=str(p.relative_to(HERE)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(HERE.rglob('*')) if p.is_file() and not p.is_symlink() and 'downloads' not in p.parts and '__pycache__' not in p.parts and p.name!='artifact_manifest.json'],archive_sha256=json.loads((OUT/'extraction_manifest.json').read_text())['archive_sha256']);(HERE/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2));print('VERIFIED',value['frames_per_method'],'frames x8trackers;152identityoracles;noreserveleft')
if __name__=='__main__':main()
