"""Metadata/exposure inventory only: no new images or annotations opened."""
from pathlib import Path
import json,hashlib,subprocess,zipfile,sys
H=Path(__file__).resolve().parent;ROOT=H.parent;meta=ROOT/'external_holdout_v55/results/source_metadata.json';official=json.loads(meta.read_text())['official_train_seqmap'];files=subprocess.run(['rg','--files',str(ROOT),'-g','*.csv'],capture_output=True,text=True,check=True).stdout.splitlines();used=set();evidence=[]
import re
for f in files:
 # Only files actually containing sequence names count as exposure. Full CSVs checked, including train-example IDs.
 text=Path(f).read_text(errors='ignore');ids=set(re.findall(r'dancetrack\d{4}',text));used|=ids
 if ids:evidence.append(dict(path=f,ids=sorted(ids)))
used.add('dancetrack0016')
# Conservatively exclude local dataset directories and existing tracker-output filenames too.
for path in (ROOT.parents[1]/'data/external').rglob('dancetrack????'):
 if path.is_dir():used.add(path.name)
for path in ROOT.rglob('dancetrack????.txt'):used.add(path.stem)
candidates=[s for s in official if s not in used];assert candidates;selected=candidates[0];assert selected!='dancetrack0016'
local=list((ROOT.parents[1]/'data/external').rglob(selected));assert not local,(selected,local)
old=json.loads((ROOT/'frozen_sequence_holdout_v67/results/frozen_plan.json').read_text());sys.path.insert(0,str(ROOT/'external_holdout_v55'));from remote_zip import RangeReader
class OfflineReader(RangeReader):
 def fetch(self,a,b):
  f=self.cache/f'{a}_{b}.bin';assert f.exists(),('metadata range not cached',a,b);v=f.read_bytes();assert len(v)==b-a;return v
archives=[]
for e in old['dataset']['archives']:
 cache=ROOT/'frozen_sequence_holdout_v67/downloads'/e['path'].replace('.zip','');r=OfflineReader('OFFLINE_METADATA_ONLY',e['size'],cache)
 with zipfile.ZipFile(r) as z:
  members=[i for i in z.infolist() if selected in Path(i.filename).parts and not i.is_dir()]
  if members:archives.append(dict(archive=e['path'],members=len(members),uncompressed_bytes=sum(i.file_size for i in members),compressed_bytes=sum(i.compress_size for i in members)))
assert archives
out=dict(selected=selected,selection_rule='First sorted official public-train DanceTrackID absent from actual project CSV exposure, no existing local sequence directory. Selected by metadata only, not outcome/appearance.',used=sorted(used),evidence=evidence,official_seqmap_source_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),archives=archives,dataset=old['dataset'],metadata_only=True,new_frames_or_GT_not_opened=True,not_independent_of_all_third_party_pretraining=True)
(H/'inventory.json').write_text(json.dumps(out,indent=2));print(selected,archives)
