import common111 as c
import json,csv,pickle,collections
p=c.verify();rows=list(csv.DictReader((c.OUT/'tracking/external/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};selection=json.loads((c.OUT/'selection.json').read_text());changes=[];combined=[]
for seed in p['seeds']:
 for kind in ['raw','selected']:
  name=f'{kind}_s{seed}'
  for seq in p['selected']+['COMBINED_SEQ']:
   a=by[seq,name]
   for ref in ['V95','V108']:
    b=by[seq,ref];delta={k:float(a[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA','FP','Frag']};changes.append(dict(seed=seed,kind=kind,scene=seq,reference=ref,**delta))
  a=by['COMBINED_SEQ',name];combined.append(dict(seed=seed,kind=kind,training_selected=selection[str(seed)],metrics={k:float(a[k]) for k in ['FN','IDSW','IDF1','HOTA','FP','Frag']},combined_pass_both=all(float(a['FN'])<=float(by['COMBINED_SEQ',ref]['FN']) and float(a['IDSW'])<float(by['COMBINED_SEQ',ref]['IDSW']) and float(a['IDF1'])>=float(by['COMBINED_SEQ',ref]['IDF1'])-1e-10 for ref in ['V95','V108']),every_scene_no_regression_both=all(float(by[seq,name]['FN'])<=float(by[seq,ref]['FN']) and float(by[seq,name]['IDSW'])<=float(by[seq,ref]['IDSW']) and float(by[seq,name]['IDF1'])>=float(by[seq,ref]['IDF1'])-1e-10 for seq in p['selected'] for ref in ['V95','V108'])))
c.write(c.OUT/'comparison_changes.csv',changes);c.save(c.OUT/'analysis.json',dict(combined=combined,old_counts=json.loads((c.parent.OUT/'data_lock.json').read_text())['counts'],new_data=json.loads((c.OUT/'data_lock.json').read_text())['counts'],development_NOT_independent=True,no_external_model_choice=True));print(json.dumps(combined,indent=2));c.verify()
