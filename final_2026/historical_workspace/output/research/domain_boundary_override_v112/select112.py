import common112 as c
import json,csv,pickle
p=c.verify();assert not (c.OUT/'selection.json').exists();rows=list(csv.DictReader((c.OUT/'tracking/oof/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};source=pickle.load((c.OUT/'identity_examples.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in source};acts=json.loads((c.OUT/'oof_actions.json').read_text());key=lambda r:(r['scene'],r['frame'],r['new_ID'],r['old_ID'])
def reason(r):
 q=idx[r['scene'],r['frame'],r['new_ID']];j=q['candidate_IDs'].index(r['old_ID']);return q['reasons'][j]
correct={key(r) for r in acts if r['method'] in ['V95','V108'] and reason(r)=='verified_prior_relink'};wrong={m:sum(r['method']==m and reason(r)=='different_person' for r in acts) for m in ['V95','V108']};selection={};checks=[]
for seed in p['seeds']:
 options=[]
 for bias in p['training']['bias_grid']:
  name=f'new_s{seed}_b{bias}';aa=[r for r in acts if r['method']==name];actual={key(r) for r in aa};retained=len(correct&actual);w=sum(reason(r)=='different_person' for r in aa);details=[]
  for seq in p['scenes']+['COMBINED_SEQ']:
   r=by[seq,name]
   for ref in ['V95','V108']:
    b=by[seq,ref];delta={k:float(r[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};details.append(dict(scene=seq,reference=ref,delta=delta,pass_metrics=delta['FN']<=0 and delta['IDSW']<=0 and delta['IDF1']>=-1e-10))
  passes=all(r['pass_metrics'] for r in details) and all(r['delta']['IDSW']<0 for r in details if r['scene']=='COMBINED_SEQ') and retained==len(correct) and w<=min(wrong.values());checks.append(dict(seed=seed,bias=bias,correct_union=len(correct),retained=retained,wrong_person=w,reference_wrong_person=wrong,details=details,eligible=passes))
  if passes:r=by['COMBINED_SEQ',name];options.append((float(r['IDSW']),-float(r['IDF1']),float(r['FN']),-bias,bias))
 chosen=min(options) if options else None;selection[str(seed)]=dict(enabled=chosen is not None,bias=chosen[-1] if chosen else None,fallback='V95 fixed seed3',training_only=True)
c.save(c.OUT/'selection.json',selection);c.save(c.OUT/'selection_checks.json',checks);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),OOF_metrics_sha256=c.sha(c.OUT/'tracking/oof/metrics.csv'),model_lock_sha256=c.sha(c.OUT/'model_lock.json'),before_external=True));print(json.dumps(selection,indent=2));c.verify()
