"""Create separate physical-identity targets; original continuity labels preserved."""
import common135 as c
import pickle,numpy as np,collections
def main():
 p=c.verify();assert not (c.OUT/'data_lock.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 natural=pickle.load(open(c.data.OUT/'examples.pkl','rb'));probes=pickle.load(open(c.parent.parent.OUT/'probe_examples.pkl','rb'));ar=pickle.load(open(c.AUDIT/'natural_audit.pkl','rb'));ap=pickle.load(open(c.AUDIT/'probe_audit.pkl','rb'));ni={(r['scene'],r['view'],r['frame'],r['new_ID'],r['old_ID']):r for r in ar};pi={(r['case'],r['old_ID']):r for r in ap};summary=[]
 for domain,rows in [('natural',natural),('augmented',probes)]:
  counts=collections.Counter()
  for i,r in enumerate(rows):
   yy=np.full(len(r['candidate_IDs']),-1,np.int64)
   for j,old in enumerate(r['candidate_IDs']):
    a=ni[r['scene'],r['view'],r['frame'],r['new_ID'],old] if domain=='natural' else pi[r['case'],old]
    selected=domain=='natural' or int(r['labels'][j])>=0
    if r['allowed'][j] and selected and not a['recent_source_conflict'] and not a['tail12_conflict']:
     if a['anchor_same_person']:yy[j]=1
     elif a['anchor_wrong_person']:yy[j]=0
    if domain=='augmented' or r['view']=='extended':
     counts['identity_positive' if yy[j]==1 else 'identity_negative' if yy[j]==0 else 'identity_masked']+=1
     if domain=='natural' and a['category']=='same_person_wrong_prior':counts['wrong_prior_as_identity_positive' if yy[j]==1 else 'wrong_prior_identity_masked']+=1
   r['identity_labels']=yy;r['row_index']=i if domain=='natural' else 1000000+i
  name=domain+'_examples.pkl'
  with (c.OUT/name).open('wb') as h:pickle.dump(rows,h,protocol=5)
  summary.append(dict(domain=domain,queries=len(rows) if domain=='augmented' else sum(r['view']=='extended' for r in rows),**dict(counts)))
 c.save(c.OUT/'data_lock.json',dict(files={name:c.sha(c.OUT/name) for name in ['natural_examples.pkl','augmented_examples.pkl']},summary=summary,original_continuity_labels_unchanged=True,GT_flags_not_runtime_inputs=True));print(summary,flush=True)
if __name__=='__main__':main()

