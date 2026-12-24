from pathlib import Path
import csv,json
H=Path(__file__).resolve().parent;P=H/'results';read=lambda p:list(csv.DictReader(p.open()));rows=read(P/'tracking/external/metrics.csv');by={(r['sequence'],r['variant']):r for r in rows};p=json.loads((P/'plan.json').read_text());changes=[]
for scene in p['selected']+['COMBINED_SEQ']:
 for method in p['methods'][:-1]:
  for ref in ['V82','Official_ByteTrack']:
   r=by[scene,method];b=by[scene,ref];changes.append(dict(sequence=scene,method=method,reference=ref,**{f'delta_{k}':float(r[k])-float(b[k]) for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']}))
with (P/'changes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(changes[0]));w.writeheader();w.writerows(changes)
summary=dict(combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'],changes=changes,scope=p['scope'],interpretation='V95 all3seeds improve combined IDSW/IDF1/HOTA vs V82 with unchanged FN/FP/Frag. Official has fewer IDSW/FP/Frag but higher FN and lower IDF1/HOTA than all own arms. V95 does not dominate official. FN difference vs official already exists in V82; cannot attribute to V95 output-ID-only branch. Same detector inputs do not make geometry/lifecycle/association equal. No training,tuning,seed selection or promotion.')
(P/'analysis.json').write_text(json.dumps(summary,indent=2));print(summary['interpretation'])
