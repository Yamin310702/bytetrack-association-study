"""Check model locks and selected-sequence GT/image integrity; never infer/train/tune."""
from pathlib import Path
import argparse,json,hashlib,configparser,csv,math
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(root=None):
 plan=json.loads((OUT/'holdout_plan.json').read_text());lock=json.loads((OUT/'freeze_lock.json').read_text());assert sha(OUT/'holdout_plan.json')==lock['plan_sha256'];assert sha(OUT/'selected_seqmap.txt')==lock['selected_seqmap_sha256']
 for r in plan['models']+plan['components']:assert sha(r['path'])==r['sha256'],f"Frozen model changed: {r['path']}"
 for p,digest in plan['source_code_sha256'].items():assert sha(p)==digest,f'Frozen source changed: {p}'
 root=Path(root or plan['local_dataset_root']);val=root if root.name=='val' else root/'val';reports=[]
 for seq in plan['selected_sequences']:
  folder=val/seq;gt=folder/'gt/gt.txt';ini=folder/'seqinfo.ini';images=folder/'img1';missing=[str(p) for p in [gt,ini,images] if not p.exists()]
  if missing:reports.append(dict(sequence=seq,ready=False,missing=missing));continue
  cfg=configparser.ConfigParser();cfg.read(ini);sec=cfg['Sequence'];n=int(sec['seqLength']);fps=float(sec['frameRate']);w=int(sec['imWidth']);h=int(sec['imHeight']);assert n>0 and fps>0 and w>0 and h>0
  extension=sec.get('imExt','.jpg');files=list(images.glob('*'+extension));indices=sorted(int(p.stem) for p in files);assert indices==list(range(1,n+1)),f'{seq}:missing/duplicate/noncontiguous images'
  seen=set();rows=0;columns=set()
  with gt.open(newline='') as handle:
   for row in csv.reader(handle):
    if not row:continue
    assert len(row)>=6;nums=[float(v) for v in row];assert all(math.isfinite(v) for v in nums);f,identity=nums[:2];assert f.is_integer() and identity.is_integer() and 1<=f<=n and identity>=0;assert nums[4]>0 and nums[5]>0;key=(int(f),int(identity));assert key not in seen;seen.add(key);rows+=1;columns.add(len(row))
  assert rows>0
  reports.append(dict(sequence=seq,ready=True,frames=n,fps=fps,width=w,height=h,GT_rows=rows,GT_columns=sorted(columns),GT_sha256=sha(gt),seqinfo_sha256=sha(ini),images_complete=True,visibility_interpretation='Do not interpret constant final1asMOT17visibility'))
 result=dict(date='2026-12-06',models_and_sources_frozen_verified=True,root=str(root),ready=all(r['ready'] for r in reports),sequences=reports,inference_performed=False,GT_not_used_for_selection_or_training=True)
 (OUT/'readiness.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root');a=p.parse_args();main(a.root)
