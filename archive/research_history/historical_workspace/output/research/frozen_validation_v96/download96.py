"""Download only the preselected clips via bounded archive ranges, then verify ZIP CRC."""
import common96 as c
from pathlib import Path,PurePosixPath
import sys,json,zipfile,stat,zlib,collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(c.ROOT/'external_holdout_v55'));from remote_zip import RangeReader
class Reader(RangeReader):
 def __init__(self,*a):super().__init__(*a);self.lru=collections.OrderedDict()
 def fetch(self,a,b):
  if (a,b) in self.lru:self.lru.move_to_end((a,b));return self.lru[a,b]
  data=super().fetch(a,b);self.lru[a,b]=data
  if len(self.lru)>3:self.lru.popitem(last=False)
  return data

def main():
 p=c.verify();data=Path(p['data_root']);assert not (c.OUT/'extraction_complete.json').exists();files=[]
 for seq in p['selected']:assert not (data/'train'/seq).exists(),('No overwriting selected holdout',seq)
 for e in p['dataset']['archives']:
  if e['path'] not in {r['archive'] for r in p['archives']}:continue
  cache=c.H/'downloads'/e['path'].replace('.zip','');cache.mkdir(parents=True,exist_ok=True);old=c.ROOT/'frozen_sequence_holdout_v67/downloads'/e['path'].replace('.zip','')
  for f in old.glob('*.bin'):
   a,b=map(int,f.stem.split('_'))
   if a>=e['size']-4*1024**2:(cache/f.name).write_bytes(f.read_bytes())
  url=f'https://huggingface.co/datasets/noahcao/dancetrack/resolve/{p["dataset"]["revision"]}/{e["path"]}';reader=Reader(url,e['size'],cache)
  with zipfile.ZipFile(reader) as z:
   infos=sorted(z.infolist(),key=lambda x:x.header_offset);members=[];runs=[]
   for i,x in enumerate(infos):
    parts=PurePosixPath(x.filename).parts;ss=[s for s in p['selected'] if s in parts]
    if not ss or x.is_dir():continue
    assert len(ss)==1 and '..' not in parts and not x.filename.startswith('/') and '\\' not in x.filename and not stat.S_ISLNK(x.external_attr>>16);seq=ss[0];j=parts.index(seq);rel=PurePosixPath(*parts[j+1:]);allowed=str(rel) in ['gt/gt.txt','seqinfo.ini'] or (len(rel.parts)==2 and rel.parts[0]=='img1' and rel.suffix=='.jpg' and rel.stem.isdigit())
    if not allowed:continue
    end=infos[i+1].header_offset if i+1<len(infos) else z.start_dir;members.append((seq,x,rel))
    if runs and runs[-1][1]==x.header_offset:runs[-1]=(runs[-1][0],end)
    else:runs.append((x.header_offset,end))
   assert sum(b-a for a,b in runs)<1024**3;spans=[(a,min(b,a+16*1024**2)) for lo,b in runs for a in range(lo,b,16*1024**2)]
   def fetch(span):a,b=span;RangeReader(url,e['size'],cache).fetch(a,b);return span
   with ThreadPoolExecutor(max_workers=4) as pool:
    for n,span in enumerate(pool.map(fetch,spans),1):reader.spans.append(span);print('RANGE',n,'/',len(spans),flush=True)
   for n,(seq,x,rel) in enumerate(members):
    payload=z.read(x);assert len(payload)==x.file_size and zlib.crc32(payload)&0xffffffff==x.CRC;dest=data/'train'/seq/Path(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload);files.append(dict(scene=seq,path=str(dest),bytes=len(payload),CRC=x.CRC,sha256=c.sha(dest)))
    if n%500==0:print('EXTRACTED',n,'/',len(members),flush=True)
 c.save(c.OUT/'extraction_complete.json',dict(selected=p['selected'],data_root=str(data),dataset_revision=p['dataset']['revision'],protocol_sha256=c.sha(c.OUT/'plan.json'),CRC_all_selected_files_verified=True,partial_archive_full_SHA_not_verified=True,files=files));c.verify();print('HOLDOUT READY',p['selected'],flush=True)
if __name__=='__main__':main()
