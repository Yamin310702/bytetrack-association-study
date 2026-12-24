"""Stage verified original assets from Kaggle ZIPs or auto-extracted input datasets."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,os,shutil,zipfile

EXPECTED_INDEX='a19c09818620a68f847eed872e2706566934f9d36f223904276b7c7b9ae1bbbc'
ZIP_HASHES={'V138_T4_Assets.zip':'63cec416acae13642f60af33ae9fcc1b421c117a304fecccc333d1a87213ce74',
            'V138_T4_Images.zip':'d379259f135f5aa814be8cf0e7106027eb9703eea491d90495b3071db26190f6'}

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def stage_assets(input_root,assets,expected_index=EXPECTED_INDEX,zip_hashes=None):
    input_root=Path(input_root).resolve();assets=Path(assets).resolve()
    assert input_root.is_dir(),'Attach the private original-assets dataset with Add Input first.'
    assert not assets.is_relative_to(input_root),'Stage assets in writable /kaggle/working, not /kaggle/input.'
    assets.mkdir(parents=True,exist_ok=True);zip_hashes=ZIP_HASHES if zip_hashes is None else zip_hashes
    by_name=defaultdict(list)
    for path in sorted(input_root.rglob('*')):
        if path.is_file():by_name[path.name].append(path)
    verified_archives={}
    def archive(name):
        if name not in verified_archives:
            candidates=by_name[name]
            valid=[p for p in candidates if file_sha(p)==zip_hashes[name]]
            verified_archives[name]=valid[0] if valid else None
        return verified_archives[name]
    def extract(name):
        p=archive(name)
        if p is None:return False
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                assert (assets.parent/info.filename).resolve().is_relative_to(assets),'Unexpected original ZIP path.'
            z.extractall(assets.parent)
        print('Restored original archive:',p,flush=True);return True
    idx=assets/'FILES_SHA256.json'
    if not idx.is_file() or file_sha(idx)!=expected_index:
        candidates=[p for p in by_name['FILES_SHA256.json'] if file_sha(p)==expected_index]
        if candidates:shutil.copyfile(candidates[0],idx)
        else:extract('V138_T4_Assets.zip')
    assert idx.is_file() and file_sha(idx)==expected_index,(
        'Original file index not found. Attach BOTH original archives as a private dataset. '
        'Kaggle auto-extracted folders are supported; attach the assets dataset, not a results ZIP.')
    index=json.loads(idx.read_text());copied=0
    def good(path,row):
        return path.is_file() and path.stat().st_size==row['bytes'] and file_sha(path)==row['sha256']
    missing=[]
    for i,row in enumerate(index):
        rel=Path(row['path']);dest=assets/rel
        assert not rel.is_absolute() and dest.resolve().is_relative_to(assets),'Unexpected index path.'
        if not good(dest,row):
            # Matching the full relative suffix preserves scene and folder identities.
            candidates=[p for p in by_name[rel.name] if p.as_posix().endswith('/'+rel.as_posix())]
            found=next((p for p in candidates if good(p,row)),None)
            if found is None:missing.append(row)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_name(dest.name+'.staging');shutil.copyfile(found,tmp)
                assert good(tmp,row);os.replace(tmp,dest);copied+=1
        if i%500==0:print('Staging / verifying',i,'/',len(index),flush=True)
    if missing:
        needed=sorted({'V138_T4_Images.zip' if 'img1' in Path(r['path']).parts else 'V138_T4_Assets.zip' for r in missing})
        for name in needed:extract(name)
    bad=[r['path'] for r in index if not good(assets/r['path'],r)]
    assert not bad,(f'{len(bad)} original files are missing/corrupt. Examples: {bad[:5]}. '
                    'Attach both original ZIP datasets with Add Input; rerun this cell. Do not weaken hashes.')
    assert file_sha(idx)==expected_index
    manifest=json.loads((assets/'manifest.json').read_text())
    assert manifest['scenes']==['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']
    assert manifest['seeds']==[20261201,20261202,20261203] and manifest['primary_seed']==20261203
    assert sum(r['frames'] for r in manifest['inputs'])==2787
    details=dict(original_index_sha256=expected_index,verified_files=len(index),copied_files=copied,
                 input_root=str(input_root),staged_root=str(assets),frames=2787,
                 no_training=True,no_tuning=True)
    print('Original assets verified:',len(index),'files; 2787 frames.',flush=True)
    return manifest,details
