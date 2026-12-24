from pathlib import Path
import json,csv,hashlib
H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/'data_plan.json').read_text());rows=list(csv.DictReader((P/'tracking/oof/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};sel={}
for s in p['seeds']:
 checks=[]
 for sc in p['scenes']+['COMBINED_SEQ']:
  b=by[sc,f'V95_s{s}'];r=by[sc,f'raw_s{s}'];d={k:float(r[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};checks.append(dict(scene=sc,delta=d,pass_safety=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=0))
 enabled=all(r['pass_safety'] for r in checks) and checks[-1]['delta']['IDSW']<0;sel[str(s)]=dict(enabled=enabled,reason='training-only closed-loop safety calibration; no external metrics',checks=checks)
assert not (P/'selection.json').exists();(P/'selection.json').write_text(json.dumps(sel,indent=2));(P/'selection_lock.json').write_text(json.dumps(dict(sha256=hashlib.sha256((P/'selection.json').read_bytes()).hexdigest(),before_external_replay=True,model_sha256=hashlib.sha256((P/'models_lock.json').read_bytes()).hexdigest())));print(json.dumps(sel,indent=2))
