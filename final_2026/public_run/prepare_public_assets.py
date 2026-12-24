"""Assemble only required runtime inputs from public code, frozen weights and MOT17.

No training, threshold changes or historical cache/reference outputs are used.
Every required file must match its original recorded SHA256.
"""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,os,shutil,zipfile

EXPECTED_INDEX='a19c09818620a68f847eed872e2706566934f9d36f223904276b7c7b9ae1bbbc'
SCENES=['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']

def file_sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def good(path,row):
 return path.is_file() and path.stat().st_size==row['bytes'] and file_sha(path)==row['sha256']

def stage(code_root,weights_root,mot_root,assets):
 code_root=Path(code_root).resolve();weights_root=Path(weights_root).resolve();mot_root=Path(mot_root).resolve();assets=Path(assets).resolve()
 assert code_root.is_dir() and weights_root.is_dir(), 'Extract code/weights ZIPs first.'
 assert mot_root.exists(), 'MOT17 path missing. Attach official MOT17.zip or its extracted train folder.'
 assert not assets.is_relative_to(code_root) and not assets.is_relative_to(weights_root), 'Use a separate output folder.'
 index_path=code_root/'portable_assets/FILES_SHA256.json'
 assert file_sha(index_path)==EXPECTED_INDEX, 'Unexpected original index. Stop; do not weaken checks.'
 original=json.loads(index_path.read_text())
 required=[r for r in original if r['path'].startswith(('code/','models/','data/')) or r['path']=='manifest.json']
 assert len(required)==2895 and sum(r['path'].startswith('models/') for r in required)==23
 assets.mkdir(parents=True,exist_ok=True)
 archive=None;members={};scene_dirs={}
 if mot_root.is_file():
  assert zipfile.is_zipfile(mot_root), 'Provide official MOT17 ZIP or an extracted folder.'
  archive=zipfile.ZipFile(mot_root)
  for name in archive.namelist():
   parts=PurePosixPath(name).parts
   for scene in SCENES:
    if scene in parts:
     pos=parts.index(scene);key='/'.join(parts[pos:]);members.setdefault(key,[]).append(name)
 else:
  for scene in SCENES:
   candidates=[]
   if mot_root.name==scene and (mot_root/'seqinfo.ini').is_file():candidates.append(mot_root)
   candidates.extend(p.parent for p in mot_root.rglob('seqinfo.ini') if p.parent.name==scene)
   candidates=list(dict.fromkeys(candidates))
   assert candidates, f'{scene} missing. Use MOT17 TRAIN data with img1, gt and seqinfo.ini.'
   scene_dirs[scene]=candidates
 used=[]
 try:
  for i,row in enumerate(required):
   rel=Path(row['path']);assert not rel.is_absolute() and '..' not in rel.parts
   dest=assets/rel
   if good(dest,row) and not (rel.parts[0]=='code' and dest.is_symlink()):continue
   dest.parent.mkdir(parents=True,exist_ok=True)
   if rel.parts[0]=='data' and archive is not None:
    key='/'.join(rel.parts[1:]);names=members.get(key,[])
    assert len(names)==1, f'Expected one official archive member: {key}; found {len(names)}.'
    data=archive.read(names[0]);assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'], f'Official data bytes differ: {key}'
    if dest.is_symlink():dest.unlink()
    tmp=dest.with_name(dest.name+'.staging');tmp.write_bytes(data);os.replace(tmp,dest)
   else:
    if rel.parts[0]=='code':candidates=[code_root/'portable_assets'/rel]
    elif rel.parts[0]=='models':candidates=[weights_root/rel]
    elif rel.parts[0]=='data':candidates=[d/Path(*rel.parts[2:]) for d in scene_dirs[rel.parts[1]]]
    else:candidates=[code_root/'portable_assets'/rel]
    source=next((p for p in candidates if good(p,row)),None)
    assert source is not None, f'Missing/corrupt required file: {row["path"]}. Stop; obtain the original file.'
    if dest.exists() or dest.is_symlink():dest.unlink()
    if rel.parts[0]=='code':shutil.copy2(source,dest)  # Keep __file__.resolve() inside the staged runtime root.
    else:dest.symlink_to(source)
   assert good(dest,row), f'Post-stage mismatch: {row["path"]}'
   if i%500==0:print('Public input verification',i,'/',len(required),flush=True)
  assert not any(p.is_symlink() for p in (assets/'code').rglob('*.py')), 'Runtime Python paths must resolve inside the staged assets root.'
 # Verify ALL files even on resumed staging; no historical outputs/caches required.
  for row in required:assert good(assets/row['path'],row),row['path']
 finally:
  if archive is not None:archive.close()
 (assets/'FILES_SHA256.json').write_text(json.dumps(required,indent=2))
 manifest=json.loads((assets/'manifest.json').read_text());assert manifest['scenes']==SCENES and sum(r['frames'] for r in manifest['inputs'])==2787
 record=dict(workflow='public_weights_plus_official_MOT17',original_index_sha256=EXPECTED_INDEX,required_verified_files=len(required),required_checkpoint_files=23,frames=2787,scenes=SCENES,original_required_bytes_verified=True,historical_cache_and_outputs_required=False,training=False,tuning=False,assets=str(assets))
 (assets/'PUBLIC_ASSET_VERIFICATION.json').write_text(json.dumps(record,indent=2))
 print('PUBLIC INPUTS VERIFIED:',len(required),'files; 23 checkpoints; 2787 frames.',flush=True)
 return manifest,record

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--code-root',required=True);p.add_argument('--weights-root',required=True);p.add_argument('--mot-root',required=True);p.add_argument('--out',required=True);a=p.parse_args();stage(a.code_root,a.weights_root,a.mot_root,a.out)
