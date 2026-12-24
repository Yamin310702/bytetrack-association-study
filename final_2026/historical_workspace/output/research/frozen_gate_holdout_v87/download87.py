"""One preselected new public sequence; network and file writes confined to its dataset/cache."""
from pathlib import Path,PurePosixPath
import json,sys,zipfile,stat,zlib,collections,hashlib
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent;ROOT=H.parent;sys.path.insert(0,str(ROOT/'external_holdout_v55'));from remote_zip import RangeReader
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
class Reader(RangeReader):
 def __init__(self,*args):super().__init__(*args);self.lru=collections.OrderedDict()
 def fetch(self,a,b):
  key=(a,b)
  if key in self.lru:self.lru.move_to_end(key);return self.lru[key]
  d=super().fetch(a,b);self.lru[key]=d
  if len(self.lru)>4:self.lru.popitem(last=False)
  return d
def main():
 import common87 as a
 a.verify();inv=json.loads((H/'inventory.json').read_text());lock=H/'results/frozen_plan.json';assert lock.exists() and sha(lock)==json.loads((H/'results/freeze_lock.json').read_text())['sha256'];seq=inv['selected'];data=ROOT.parents[1]/'data/external/dancetrack_unseen_v87';assert not (data/'train'/seq).exists(),'Never re-extract or replace this holdout after inspection';files=[]
 for e in inv['dataset']['archives']:
  if e['path'] not in [x['archive'] for x in inv['archives']]:continue
  cache=H/'downloads'/e['path'].replace('.zip','');cache.mkdir(parents=True,exist_ok=True)
  # Copy only already-public cached ZIP directory metadata; no prior sequence payload reused.
  old=ROOT/'frozen_sequence_holdout_v67/downloads'/e['path'].replace('.zip','')
  for f in old.glob('*.bin'):
   a,b=map(int,f.stem.split('_'))
   if a>=e['size']-4*1024*1024:(cache/f.name).write_bytes(f.read_bytes())
  url=f'https://huggingface.co/datasets/noahcao/dancetrack/resolve/{inv["dataset"]["revision"]}/{e["path"]}';reader=Reader(url,e['size'],cache)
  with zipfile.ZipFile(reader) as z:
   infos=sorted(z.infolist(),key=lambda i:i.header_offset);members=[];runs=[]
   for i,x in enumerate(infos):
    parts=PurePosixPath(x.filename).parts
    if seq not in parts or x.is_dir():continue
    assert '..' not in parts and not x.filename.startswith('/') and '\\' not in x.filename and not stat.S_ISLNK(x.external_attr>>16);j=parts.index(seq);rel=PurePosixPath(*parts[j+1:]);allowed=str(rel) in ['gt/gt.txt','seqinfo.ini'] or (len(rel.parts)==2 and rel.parts[0]=='img1' and rel.suffix=='.jpg' and rel.stem.isdigit())
    if not allowed:continue
    end=infos[i+1].header_offset if i+1<len(infos) else z.start_dir;members.append((x,rel))
    if runs and runs[-1][1]==x.header_offset:runs[-1]=(runs[-1][0],end)
    else:runs.append((x.header_offset,end))
   assert sum(b-a for a,b in runs)<2*1024**3;spans=[(a,min(b,a+16*1024**2)) for st,b in runs for a in range(st,b,16*1024**2)]
   def get(span):
    a,b=span;r=RangeReader(url,e['size'],cache);r.fetch(a,b);return span
   with ThreadPoolExecutor(max_workers=4) as pool:
    for n,span in enumerate(pool.map(get,spans)):reader.spans.append(span);print('DOWNLOADED',n+1,'/',len(spans),flush=True)
   for n,(x,rel) in enumerate(members):
    b=z.read(x);assert len(b)==x.file_size and zlib.crc32(b)&0xffffffff==x.CRC;dest=data/'train'/seq/Path(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b);files.append(dict(path=str(dest),bytes=len(b),sha256=sha(dest),CRC=x.CRC))
    if n%500==0:print('EXTRACTED',n,'/',len(members),flush=True)
 out=dict(selected=seq,files=files,data_root=str(data),revision=inv['dataset']['revision'],CRC_all_files_verified=True,partial_archive=True,full_archive_SHA_verified=False,protocol_sha256=sha(lock));(H/'results/external_extraction.json').write_text(json.dumps(out,indent=2));print('NEW SEQUENCE READY',seq,flush=True)
if __name__=='__main__':main()
