"""Add hash sidecars required by the native evaluator for copied frozen controls."""
import common92 as c
import time

def main():
 p=c.verify();pending={(s,m) for s in p['scenes'] for m in ['V82']+list(p['controls'])};checks=[]
 while pending:
  ready=[]
  for seq,m in sorted(pending):
   f=c.OUT/'tracking/internal/MOT17/trackers'/m/'data'/f'{seq}.txt';src=c.a.OUT/'tracking/internal/MOT17/trackers'/m/'data'/f'{seq}.txt'
   if not f.exists() or c.sha(f)!=c.sha(src):continue
   c.save(f.with_suffix('.json'),dict(prediction_sha256=c.sha(f),archived_source=str(src),GT_runtime=False,unchanged_control=True));checks.append(dict(scene=seq,method=m,exact_sha256=c.sha(f)));ready.append((seq,m))
  pending-=set(ready)
  if pending:time.sleep(2)
 c.save(c.OUT/'control_metadata_checks.json',checks);print('Control metadata complete;12 archived predictions hash-exact.',flush=True)
if __name__=='__main__':main()
