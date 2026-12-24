"""Exact deduplication only, before training. No new label/threshold choices."""
import common100 as c
import json,pickle,hashlib,collections,shutil,numpy as np
p=c.verify();P=c.OUT;assert not (P/'train_plan.json').exists();path=P/'examples.pkl';data=pickle.load(path.open('rb'));shutil.copyfile(path,P/'examples_before_second_rank_dedup.pkl');seen={};ranks=[]
for r in data['ranks']:
 h=hashlib.sha256(repr((r['scene'],r['frame'],r['stage'])).encode())
 for k in ['posp','posq','negp','negq']:h.update(np.asarray(r[k],np.float32).tobytes())
 for k in ['posr','negr']:h.update(np.asarray(r[k],np.float32).tobytes())
 key=h.hexdigest()
 if key in seen:ranks[seen[key]]['hard']=bool(ranks[seen[key]]['hard'] or r['hard'])
 else:seen[key]=len(ranks);ranks.append(r)
data['ranks']=ranks;pickle.dump(data,path.open('wb'),protocol=5);col=json.loads((P/'collection.json').read_text());col['rank_dedup_removed']=sum(r['column_rival_pairs'] for r in col['per_scene'])-len(ranks)
for row in col['per_scene']:row['column_rival_pairs']=sum(r['scene']==row['scene'] for r in ranks)
col['examples_sha256']=c.sha(path);col['dedup_source_sha256']=c.sha(c.H/'clean100.py');c.save(P/'collection.json',col);print('DEDUP completed; final row/rival counts',len(data['rows']),len(ranks))
