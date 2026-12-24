"""Sequence names / archive directory metadata only, before new image or GT access."""
from pathlib import Path
import sys,json,re,zipfile,hashlib,collections
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';OUT.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((ROOT/'frozen_gate_holdout_v87/inventory.json').read_text());official=old['dataset']['official_train_seqmap'];used=set(old['used'])|{'dancetrack0016','dancetrack0020'};evidence=[]
for f in ROOT.rglob('*.csv'):
 ids=set();carry=''
 with f.open(errors='ignore') as fh:
  while True:
   block=fh.read(2*1024*1024)
   if not block:break
   text=carry+block;ids.update(re.findall(r'dancetrack\d{4}',text));carry=text[-32:]
 if ids:used.update(ids);evidence.append(dict(path=str(f),sequence_names=sorted(ids)))
for f in ROOT.rglob('dancetrack????.txt'):used.add(f.stem)
for f in (ROOT.parents[1]/'data/external').rglob('dancetrack????'):
 if f.is_dir():used.add(f.name)
selected=[s for s in official if s not in used][:3];assert len(selected)==3 and not {'dancetrack0016','dancetrack0020'}&set(selected)
assert all(not list((ROOT.parents[1]/'data/external').rglob(s)) for s in selected)
sys.path.insert(0,str(ROOT/'external_holdout_v55'));from remote_zip import RangeReader
class OfflineReader(RangeReader):
 def fetch(self,a,b):
  f=self.cache/f'{a}_{b}.bin';assert f.exists(),('Metadata range not cached',a,b);d=f.read_bytes();assert len(d)==b-a;return d
archives=[]
for e in old['dataset']['archives']:
 cache=ROOT/'frozen_sequence_holdout_v67/downloads'/e['path'].replace('.zip','');r=OfflineReader('OFFLINE_METADATA_ONLY',e['size'],cache)
 with zipfile.ZipFile(r) as z:
  for s in selected:
   members=[i for i in z.infolist() if s in Path(i.filename).parts and not i.is_dir()]
   if members:archives.append(dict(sequence=s,archive=e['path'],members=len(members),frame_members=sum('/img1/' in i.filename for i in members),compressed_bytes=sum(i.compress_size for i in members),uncompressed_bytes=sum(i.file_size for i in members)))
assert {r['sequence'] for r in archives}==set(selected)
d=dict(selected=selected,selection_rule='First3sorted official public-train sequences absent from actual CSV exposure, previous predicted filenames and all existing local sequence directories. Metadata-only choice before any new pixels/GT.',used=sorted(used),prior_exposure_evidence=evidence,prior_inventory_sha256=sha(ROOT/'frozen_gate_holdout_v87/inventory.json'),dataset=old['dataset'],archives=archives,metadata_only=True,no_new_images_or_GT_opened=True,not_new_domain_or_third_party_pretraining_independence=True)
(OUT/'inventory.json').write_text(json.dumps(d,indent=2));print(json.dumps(dict(selected=selected,archives=archives,prior_used_count=len(used)),indent=2))
if __name__=='__main__':pass
