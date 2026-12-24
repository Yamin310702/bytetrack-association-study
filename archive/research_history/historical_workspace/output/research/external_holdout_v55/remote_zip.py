"""Bounded HTTP Range reader. Refuses servers that return a full archive."""
from pathlib import Path
import io,requests,re,hashlib,json,time
class RangeReader(io.RawIOBase):
 def __init__(self,url,size,cache):self.url=url;self.size=size;self.pos=0;self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True);self.session=requests.Session();self.memory={};self.spans=[];self.network_bytes=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  if self.pos<0:raise ValueError('Negative seek')
  return self.pos
 def fetch(self,start,end):
  assert 0<=start<end<=self.size and end-start<=20*1024*1024
  path=self.cache/f'{start}_{end}.bin'
  if path.exists():data=path.read_bytes();assert len(data)==end-start;return data
  for attempt in range(4):
   try:
    sep='&' if '?' in self.url else '?';u=self.url+sep+f'byte_start={start}&byte_end={end-1}'
    with self.session.get(u,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'},stream=True,timeout=(20,60)) as r:
     assert r.status_code==206,('Range not honored',r.status_code)
     match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''));assert match and tuple(map(int,match.groups()))==(start,end-1,self.size),r.headers.get('Content-Range')
     data=b''.join(r.iter_content(1024*1024));assert len(data)==end-start
    path.write_bytes(data);self.network_bytes+=len(data);return data
   except Exception:
    if attempt==3:raise
    time.sleep(attempt+1)
 def prime(self,start,end):
  for a in range(start,end,16*1024*1024):
   b=min(a+16*1024*1024,end);data=self.fetch(a,b);self.spans.append((a,b));print('RANGE',a,b,'MiB',round(len(data)/1024**2,1),flush=True)
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  end=min(self.size,self.pos+n);parts=[]
  while self.pos<end:
   span=next(((a,b) for a,b in self.spans if a<=self.pos<b),None)
   if span:
    a,b=span;stop=min(end,b);data=self.fetch(a,b);parts.append(data[self.pos-a:stop-a]);self.pos=stop
   else:
    stop=min(end,self.pos+16*1024*1024);data=self.fetch(self.pos,stop);parts.append(data);self.pos=stop
  return b''.join(parts)
