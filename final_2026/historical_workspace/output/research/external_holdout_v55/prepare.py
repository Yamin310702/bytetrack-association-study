from pathlib import Path,PurePosixPath
import requests,json,hashlib,zipfile,stat,argparse,zlib,configparser
from remote_zip import RangeReader
H=Path(__file__).resolve().parent;OUT=H/'results';ROOT=H.parent;DATA=ROOT.parent.parent/'data/external/dancetrack_fresh_train_v55';SELECTED=['dancetrack0001','dancetrack0002','dancetrack0006']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def metadata():
 # Metadata only: no frame, annotation, tracking metric or archive payload is inspected.
 official='https://raw.githubusercontent.com/DanceTrack/DanceTrack/main/dancetrack/train_seqmap.txt';r=requests.get(official,timeout=30);r.raise_for_status();names=sorted(x.strip() for x in r.text.splitlines() if x.strip() and x.strip()!='name');assert names[:3]==SELECTED
 used=set()
 for f in ROOT.glob('independent_dancetrack_v*/results/holdout_plan.json'):used.update(json.loads(f.read_text()).get('selected_sequences',[]))
 assert not set(SELECTED)&used
 r=requests.get('https://huggingface.co/api/datasets/noahcao/dancetrack',timeout=30);r.raise_for_status();info=r.json();revision=info['sha'];r=requests.get(f'https://huggingface.co/api/datasets/noahcao/dancetrack/tree/{revision}',timeout=30);r.raise_for_status();files=[f for f in r.json() if f['path'] in ['train1.zip','train2.zip']];assert len(files)==2
 snapshot=dict(selected=SELECTED,selection_rule='First3sortedofficialtrainIDs, selected before image/GT/metric inspection; never used for this project training. Public-train partition repurposed solely as locked project holdout, not official hidden test.',official_train_seqmap=r.text if False else names,previously_used_sequences=sorted(used),revision=revision,archives=files,sources=[official,'https://github.com/DanceTrack/DanceTrack','https://huggingface.co/datasets/noahcao/dancetrack'],data_root=str(DATA),images_or_GT_downloaded=False)
 save(OUT/'source_metadata.json',snapshot);print(json.dumps(dict(selected=SELECTED,revision=revision,files=[dict(path=f['path'],bytes=f['size']) for f in files]),indent=2),flush=True)
def freeze():
 meta=json.loads((OUT/'source_metadata.json').read_text());models=[]
 for seed in [20261201,20261202,20261203]:
  for label,folder in [('original_V31',ROOT/'shared_yolov8_motion/rollout_data_v31/results/models'/f's{seed}'),('V52_calibration',ROOT/'calibrated_fusion_v52/results/models/separate'/f's{seed}'),('V54_unconstrained',ROOT/'retention_selection_v54/results/models/unconstrained'/f's{seed}'),('V54_retention',ROOT/'retention_selection_v54/results/models/retention'/f's{seed}')]:
   path=folder/'best.pt';assert path.exists();models.append(dict(method=label,seed=seed,path=str(path),sha256=sha(path)))
 original=json.loads((ROOT/'shared_yolov8_motion/rollout_data_v31/results/plan.json').read_text());components=[original['frozen_detector'],original['encoder']]
 plan=dict(selected=SELECTED,source_metadata_sha256=sha(OUT/'source_metadata.json'),models=models,components=components,restriction='No training,selection,threshold or seed tuning on these3sequences; all12methods reported, no winner chosen from test results; official-train subset is project-held-out transfer test, not leaderboard test.',settings=dict(resolution=640,score_floor=.1,high=.6,high_iou=.3,low_iou=.5,max_low_gap=4,gallery='same high-only EMA',retention='int sequence fps',all_frames=True),data_root=str(DATA),code={str(H/f):sha(H/f) for f in ['prepare.py','remote_zip.py','pipeline.py']})
 path=OUT/'evaluation_plan.json'
 if path.exists():assert json.loads(path.read_text())==plan
 else:save(path,plan)
 save(OUT/'freeze_lock.json',dict(plan_sha256=sha(path)));print('EVALUATION FROZEN BEFORE EXTRACTION',flush=True)
def extract():
 meta=json.loads((OUT/'source_metadata.json').read_text());plan=json.loads((OUT/'evaluation_plan.json').read_text());assert sha(OUT/'evaluation_plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['plan_sha256'];assert sha(OUT/'source_metadata.json')==plan['source_metadata_sha256']
 for p,h in plan['code'].items():assert sha(p)==h
 manifest=[];found=set();network=0
 for archive in meta['archives']:
  name=archive['path'];url=f'https://huggingface.co/datasets/noahcao/dancetrack/resolve/{meta["revision"]}/{name}';reader=RangeReader(url,archive['size'],H/'downloads'/name.replace('.zip',''))
  with zipfile.ZipFile(reader) as z:
   allinfo=sorted(z.infolist(),key=lambda q:q.header_offset);members=[];runs=[]
   for i,entry in enumerate(allinfo):
    parts=PurePosixPath(entry.filename).parts;matches=[(j,s) for j,s in enumerate(parts) if s in SELECTED]
    if not matches or entry.is_dir():continue
    assert len(matches)==1 and '..' not in parts and not entry.filename.startswith('/') and '\\' not in entry.filename
    j,seq=matches[0];rel=PurePosixPath(*parts[j+1:]);allowed=str(rel) in ['gt/gt.txt','seqinfo.ini'] or (len(rel.parts)==2 and rel.parts[0]=='img1' and rel.suffix.lower()=='.jpg' and rel.stem.isdigit())
    if not allowed:continue
    assert not stat.S_ISLNK(entry.external_attr>>16);end=allinfo[i+1].header_offset if i+1<len(allinfo) else z.start_dir;members.append((entry,seq,rel));found.add(seq)
    if runs and runs[-1][1]==entry.header_offset:runs[-1]=(runs[-1][0],end)
    else:runs.append((entry.header_offset,end))
   print('ARCHIVE SELECTED',name,'files',len(members),'download MiB',round(sum(b-a for a,b in runs)/1024**2,1),flush=True)
   assert sum(b-a for a,b in runs)<=1024**3,'Selected payload unexpectedly exceeds1GiB'
   for a,b in runs:reader.prime(a,b)
   for i,(entry,seq,rel) in enumerate(members):
    dest=DATA/'train'/seq/Path(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True);payload=z.read(entry);assert len(payload)==entry.file_size and (zlib.crc32(payload)&0xffffffff)==entry.CRC;dest.write_bytes(payload);manifest.append(dict(sequence=seq,path=str(dest.relative_to(DATA)),bytes=len(payload),sha256=sha(dest),zip_crc=entry.CRC))
    if i%400==0:print('EXTRACTED',name,i,'/',len(members),flush=True)
  network+=reader.network_bytes
 assert found==set(SELECTED);save(OUT/'extraction.json',dict(files=manifest,network_bytes=network,partial_archive_extraction=True,full_archive_sha_not_verified=True,per_file_CRC_checked=True,revision=meta['revision']));print('EXTRACTION COMPLETE',len(manifest),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['metadata','freeze','extract'],required=True);args=a.parse_args();globals()[args.step]()
