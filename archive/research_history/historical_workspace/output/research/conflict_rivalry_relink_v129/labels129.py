"""Offline conservative conflict labels, hard-negative and temporal rivalry mining."""
import common129 as c
import numpy as np,pickle,json,collections,hashlib
def main():
 p=c.verify();lock=json.loads((c.OUT/'feature_lock.json').read_text())
 for x in lock['files']:assert c.sha(x['path'])==x['sha256']
 owner=c.parent.data.module('owner129',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;old=pickle.load(open(c.parent.OUT/'examples.pkl','rb'));lookup={(r['scene'],r['view'],r['frame'],r['new_ID']):r for r in old};rows=[];auxout=[];sums=[]
 for inp in p['inputs']:
  seq=inp['scene'];gt=np.loadtxt(next(x['path'] for x in p['GT'] if x['scene']==seq),delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  def conflict(refs):
   y=[own(ref) for ref in refs];known=[x for x in y if x is not None]
   if len(set(known))>=2:return 1
   if len(y)>=2 and len(known)==len(y) and len(set(known))==1:return 0
   return -1
  for fr in c.records(seq):
   for view in ['stock','extended']:
    for q in fr[view]:
     r=dict(lookup[seq,view,q['frame'],q['new_ID']]);assert np.array_equal(r['pair'],q['pair']);conf=np.array([conflict(refs) for refs in q['source_refs']],np.int64);rv=q['rivalry'];rival=(rv[:,0]>=.8)|(rv[:,2]>=.8)|(rv[:,5]>=.8);hard=r['hard_negative']|((r['labels']==0)&((conf==1)|rival));r.update(context=q['context'],source=q['source'],source_conflict=conf,rivalry=rival,hard_negative=hard);rows.append(r)
  raw=pickle.load(open(c.OUT/'aux_raw'/f'{seq}.pkl','rb'));groups=collections.defaultdict(list)
  for r in raw:
   y=conflict(r['refs']);r=dict(r,label=y,case=f'{seq}:{r["frame"]}:{r["source_ID"]}');groups[y].append(r)
  kept=[]
  for y in [0,1]:
   rr=sorted(groups[y],key=lambda r:hashlib.sha256(r['case'].encode()).hexdigest())[:p['optimizer']['aux_cap_per_class_per_scene']];kept+=rr
  auxout.extend(kept);rr=[r for r in rows if r['scene']==seq and r['view']=='extended'];sums.append(dict(scene=seq,natural_queries=len(rr),candidate_conflict_negatives=sum(int(((r['labels']==0)&r['allowed']&(r['source_conflict']==1)).sum()) for r in rr),rivalry_negatives=sum(int(((r['labels']==0)&r['allowed']&r['rivalry']).sum()) for r in rr),eligible_hard_negatives=sum(int((r['hard_negative']&r['allowed']).sum()) for r in rr),positive_pairs=sum(int(((r['labels']==1)&r['allowed']).sum()) for r in rr),aux_clean_available=len(groups[0]),aux_conflict_available=len(groups[1]),aux_unknown_masked=len(groups[-1]),aux_clean_kept=sum(r['label']==0 for r in kept),aux_conflict_kept=sum(r['label']==1 for r in kept)));print('LABEL',sums[-1],flush=True)
 # Earlier unsafe-vs-later verified correct source use, offline training labels only.
 temporal=[]
 for inp in p['inputs']:
  seq=inp['scene'];byold=collections.defaultdict(list)
  for i,r in enumerate(rows):
   if r['scene']!=seq or r['view']!='extended':continue
   for j,oldid in enumerate(r['candidate_IDs']):
    if r['allowed'][j] and r['labels'][j]>=0:byold[oldid].append((r['frame'],i,j,int(r['labels'][j])))
  for oldid,ss in byold.items():
   for f,i,j,y in ss:
    if y!=0:continue
    later=[(ff,ii,jj) for ff,ii,jj,yy in ss if yy==1 and 0<ff-f<=2*inp['fps']]
    if later:
     ff,ii,jj=min(later);temporal.append(dict(scene=seq,old_ID=oldid,negative_row=i,negative_candidate=j,positive_row=ii,positive_candidate=jj,gap=ff-f))
 for name,value in [('examples.pkl',rows),('source_aux.pkl',auxout),('temporal_rivals.pkl',temporal)]:
  with (c.OUT/name).open('wb') as h:pickle.dump(value,h,protocol=5)
 c.write(c.OUT/'data_summary.csv',sums);c.save(c.OUT/'data_lock.json',dict(files={name:c.sha(c.OUT/name) for name in ['examples.pkl','source_aux.pkl','temporal_rivals.pkl']},summary=sums,temporal_rival_pairs=len(temporal),unknown_not_negative=True))
if __name__=='__main__':main()
