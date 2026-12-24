import common139 as c
import pickle,json,collections
def main():
 p=c.verify();assert not (c.OUT/'data_lock.json').exists();lock=json.loads((c.OUT/'feature_lock.json').read_text());labels=pickle.load(open(c.parent.parent.parent.OUT/'natural_examples.pkl','rb'));lookup={(r['scene'],r['frame'],r['new_ID']):r for r in labels if r['view']=='extended'};summary=[];files=[]
 for f in lock['files']:
  assert c.sha(f['path'])==f['sha256'];rows=pickle.load(open(f['path'],'rb'));counts=collections.Counter();safe_queries=set();unsafe_queries=set();safe_videos=set()
  for r in rows:
   assert r['scene']!=f['held_scene'];q=lookup[r['scene'],r['frame'],r['new_ID']];j=q['candidate_IDs'].index(r['old_ID']);y=int(q['labels'][j]);reason=q['reasons'][j]
   if y==1 and int(q['source_conflict'][j])==1:y=-1;reason='verified_prior_but_mixed_tail_masked'
   r.update(label=y,reason=reason,hard_negative=y==0 and (bool(q['hard_negative'][j]) or r['actual_scope']))
   cat={1:'safe',0:'unsafe',-1:'unknown'}[y];counts[cat]+=1
   if r['A0']<=0:counts['blocked_'+cat]+=1
   if r['actual_scope']:counts['actual_scope_'+cat]+=1
   if y==1:safe_queries.add(r['case']);safe_videos.add(r['scene'])
   elif y==0:unsafe_queries.add(r['case'])
   if r['hard_negative']:counts['hard_negatives']+=1
  path=c.OUT/'labeled'/f's{f["seed"]}_{f["held_scene"]}.pkl';path.parent.mkdir(exist_ok=True,parents=True)
  with path.open('wb') as h:pickle.dump(rows,h,protocol=5)
  support=len(safe_queries)>=5 and len(unsafe_queries)>=5;record=dict(seed=f['seed'],held_scene=f['held_scene'],safe_queries=len(safe_queries),unsafe_queries=len(unsafe_queries),safe_videos=len(safe_videos),training_supported=support,**dict(counts));summary.append(record);files.append(dict(**{k:f[k] for k in ['seed','held_scene','fit_scenes']},path=str(path),sha256=c.sha(path),training_supported=support));print('LABELS',record,flush=True)
 c.write(c.OUT/'label_summary.csv',summary);c.save(c.OUT/'data_lock.json',dict(files=files,summary=summary,unknown_not_negative=True,original_labels_unchanged=True,features_locked_before_labels=True))
if __name__=='__main__':main()
