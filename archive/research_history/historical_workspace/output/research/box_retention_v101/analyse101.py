from pathlib import Path
import json,csv,collections
H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/'plan.json').read_text());changes=[]
for phase in ['oof','external']:
 rows=list(csv.DictReader((P/'tracking'/phase/'metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};scenes=list(json.loads((P/f'{phase}_layout.json').read_text()))+['COMBINED_SEQ']
 for sc in scenes:
  for s in p['seeds']:
   b=by[sc,f'V95_s{s}']
   for arm in ['V100','keep_new','keep_bridge']+(['selected'] if phase=='external' else []):
    r=by[sc,f'{arm}_s{s}'];d={k:float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']};changes.append(dict(phase=phase,sequence=sc,seed=s,method=arm,**{f'delta_{k}':v for k,v in d.items()},meets_target=d['FN']<=0 and d['IDSW']<0 and d['IDF1']>=0))
with (P/'changes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
sel=json.loads((P/'selection.json').read_text());summary=dict(selected={s:r['method'] for s,r in sel.items()},combined=[r for r in changes if r['sequence']=='COMBINED_SEQ'],all_changes=changes,scope=p['scope'],no_training=True,no_external_tuning=True);(P/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(dict(selected=summary['selected'],external=[r for r in summary['combined'] if r['phase']=='external']),indent=2))
