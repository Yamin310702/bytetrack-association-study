from pathlib import Path
import json,csv
H=Path(__file__).resolve().parent;P=H/'results';p=json.loads((P/'data_plan.json').read_text());sel=json.loads((P/'selection.json').read_text());changes=[]
for phase in ['oof','external']:
 rows=list(csv.DictReader((P/'tracking'/phase/'metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};scenes=list(json.loads((P/f'{phase}_layout.json').read_text()))+['COMBINED_SEQ']
 for sc in scenes:
  for seed in p['seeds']:
   base=by[sc,f'V95_s{seed}']
   for arm in (['raw','selected','V99'] if phase=='external' else ['raw']):
    r=by[sc,f'{arm}_s{seed}'];d={k:float(r[k])-float(base[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']};changes.append(dict(phase=phase,sequence=sc,seed=seed,arm=arm,**{f'delta_{k}':v for k,v in d.items()},meets_target=d['IDSW']<0 and d['FN']<=0 and d['IDF1']>=0))
with (P/'changes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
summary=dict(training_safety_enabled={s:r['enabled'] for s,r in sel.items()},combined_changes=[r for r in changes if r['sequence']=='COMBINED_SEQ'],all_changes=changes,external_is_already_audited_development=True,no_external_tuning=True,no_best_seed_promotion=True);(P/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='all_changes'},indent=2))
