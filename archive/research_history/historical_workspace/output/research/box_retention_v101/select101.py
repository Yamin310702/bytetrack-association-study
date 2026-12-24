from pathlib import Path
import json,csv,hashlib
H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/'plan.json').read_text());rows=list(csv.DictReader((P/'tracking/oof/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};sel={}
for s in p['seeds']:
 eligible=[];details=[]
 for arm in ['keep_new','keep_bridge']:
  checks=[]
  for sc in p['train_scenes']+['COMBINED_SEQ']:
   b=by[sc,f'V95_s{s}'];r=by[sc,f'{arm}_s{s}'];d={k:float(r[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};checks.append(dict(sequence=sc,delta=d,pass_safety=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=0))
  ok=all(r['pass_safety'] for r in checks) and checks[-1]['delta']['IDSW']<0;details.append(dict(method=arm,eligible=ok,checks=checks))
  if ok:
   r=by['COMBINED_SEQ',f'{arm}_s{s}'];eligible.append((int(r['IDSW']),-float(r['IDF1']),int(r['FN']),0 if arm=='keep_new' else 1,arm))
 sel[str(s)]=dict(method=min(eligible)[-1] if eligible else 'V95',candidates=details,training_only=True)
assert not (P/'selection.json').exists();(P/'selection.json').write_text(json.dumps(sel,indent=2));(P/'selection_lock.json').write_text(json.dumps(dict(sha256=hashlib.sha256((P/'selection.json').read_bytes()).hexdigest(),before_external_candidates=True)));print({s:r['method'] for s,r in sel.items()})
