"""Bounded public HTTP ranges; extracts only selected image/GT files, verifies ZIP CRCs."""
import common as c
import zipfile,json,stat,zlib,collections
from pathlib import PurePosixPath
source=c.module('v67_range_reader',c.ROOT/'external_holdout_v55/remote_zip.py')
class Reader(source.RangeReader):
 def __init__(self,*args):super().__init__(*args);self.lru=collections.OrderedDict()
 def fetch(self,a,b):
  key=(a,b)
  if key in self.lru:self.lru.move_to_end(key);return self.lru[key]
  data=super().fetch(a,b);self.lru[key]=data
  if len(self.lru)>4:self.lru.popitem(last=False)
  return data
def main():
 p=c.verify();assert (c.OUT/'preflight.json').exists(),'Run adapter parity first';manifest=[];found=set();network=0
 for archive in p['dataset']['archives']:
  name=archive['path'];url=f'https://huggingface.co/datasets/noahcao/dancetrack/resolve/{p["dataset"]["revision"]}/{name}';reader=Reader(url,archive['size'],c.HERE/'downloads'/name.replace('.zip',''))
  with zipfile.ZipFile(reader) as z:
   infos=sorted(z.infolist(),key=lambda q:q.header_offset);members=[];runs=[]
   for i,entry in enumerate(infos):
    parts=PurePosixPath(entry.filename).parts;hit=[j for j,s in enumerate(parts) if s in p['selected']]
    if not hit or entry.is_dir():continue
    assert len(hit)==1 and '..' not in parts and not entry.filename.startswith('/') and '\\' not in entry.filename;idx=hit[0];seq=parts[idx];rel=PurePosixPath(*parts[idx+1:]);allowed=str(rel) in ['gt/gt.txt','seqinfo.ini'] or (len(rel.parts)==2 and rel.parts[0]=='img1' and rel.suffix.lower()=='.jpg' and rel.stem.isdigit())
    if not allowed:continue
    assert not stat.S_ISLNK(entry.external_attr>>16);end=infos[i+1].header_offset if i+1<len(infos) else z.start_dir;members.append((entry,seq,rel));found.add(seq)
    if runs and runs[-1][1]==entry.header_offset:runs[-1]=(runs[-1][0],end)
    else:runs.append((entry.header_offset,end))
   payload=sum(b-a for a,b in runs);assert payload<=2*1024**3,'Selected compressed payload exceeds2GiB guard';print('ARCHIVE',name,'files',len(members),'selected MiB',round(payload/1024**2,1),flush=True)
   for a,b in runs:reader.prime(a,b)
   for i,(entry,seq,rel) in enumerate(members):
    dest=c.DATA/'train'/seq/c.Path(*rel.parts);data=z.read(entry);assert len(data)==entry.file_size and zlib.crc32(data)&0xffffffff==entry.CRC;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);manifest.append(dict(sequence=seq,path=str(dest.relative_to(c.DATA)),bytes=len(data),sha256=c.sha(dest),ZIP_CRC=entry.CRC))
    if i%500==0:print('EXTRACTED',name,i,'/',len(members),flush=True)
  network+=reader.network_bytes
 assert found==set(p['selected']);c.save(c.OUT/'extraction.json',dict(files=manifest,network_bytes=network,revision=p['dataset']['revision'],all_selected_files_CRC_verified=True,partial_archive=True,full_archive_SHA_not_verified=True));print('DOWNLOAD COMPLETE',len(manifest),flush=True)
if __name__=='__main__':main()
