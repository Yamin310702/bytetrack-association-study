"""Verify frozen archive, extract ONLY preselected sequences, check GT/images. No inference."""
from pathlib import Path,PurePosixPath
import json,hashlib,zipfile,shutil,stat,os,subprocess,sys,datetime
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ARCHIVE=HERE/'downloads/val.zip.part'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def main():
 plan=json.loads((OUT/'holdout_plan.json').read_text());lock=json.loads((OUT/'freeze_lock.json').read_text());assert digest(OUT/'holdout_plan.json')==lock['plan_sha256']
 for r in plan['models']+plan['components']:assert digest(r['path'])==r['sha256']
 for p,expected in plan['source_code_sha256'].items():assert digest(p)==expected
 assert ARCHIVE.is_file(),'Download val.zip.part first';actual=digest(ARCHIVE);assert actual==plan['download']['sha256'],f'Archive SHA mismatch: {actual}'
 target=Path(plan['local_dataset_root'])/'val';selected=set(plan['selected_sequences']);entries=[];seen=set()
 with zipfile.ZipFile(ARCHIVE) as z:
  for info in z.infolist():
   parts=PurePosixPath(info.filename).parts
   matches=[(i,p) for i,p in enumerate(parts) if p in selected]
   if not matches or info.is_dir():continue
   assert len(matches)==1 and '..' not in parts and not info.filename.startswith('/') and '\\' not in info.filename
   i,seq=matches[0];rel=PurePosixPath(*parts[i+1:]);name=str(rel)
   allowed=name in ['gt/gt.txt','seqinfo.ini'] or (len(rel.parts)==2 and rel.parts[0]=='img1' and rel.suffix.lower() in ['.jpg','.jpeg','.png'] and rel.stem.isdigit())
   if not allowed:continue
   assert not stat.S_ISLNK(info.external_attr>>16),'Symlink not allowed';dest=target/seq/Path(*rel.parts);assert str(dest.resolve()).startswith(str(target.resolve())+os.sep);assert str(dest) not in seen;seen.add(str(dest));dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.name+'.extracting');h=hashlib.sha256();size=0
   with z.open(info) as source,tmp.open('wb') as out:
    while chunk:=source.read(1024*1024):out.write(chunk);h.update(chunk);size+=len(chunk)
   assert size==info.file_size;os.replace(tmp,dest);entries.append(dict(sequence=seq,path=str(dest.relative_to(target)),bytes=size,sha256=h.hexdigest(),zip_crc32=f'{info.CRC:08x}'))
   if len(entries)%500==0:print('EXTRACTED',len(entries),'selected files',flush=True)
 assert {r['sequence'] for r in entries}==selected
 ready=subprocess.run([sys.executable,str(HERE/'check_ready.py'),'--root',str(target.parent)],check=True,capture_output=True,text=True);status=json.loads((OUT/'readiness.json').read_text());assert status['ready'],ready.stdout
 (OUT/'extraction_manifest.json').write_text(json.dumps(dict(archive_sha256=actual,archive_bytes=ARCHIVE.stat().st_size,selected_sequences=sorted(selected),reserve_sequences_extracted=False,extracted_files=entries,checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),inference_performed=False),indent=2));print('SELECTED DATA GT/IMAGE READINESS PASS',[(r['sequence'],r['frames'],r['GT_rows']) for r in status['sequences']],flush=True)
if __name__=='__main__':main()
