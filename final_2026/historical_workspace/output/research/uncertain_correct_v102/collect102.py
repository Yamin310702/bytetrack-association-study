"""GT used offline only; baseline generator, actual observation history, no external data."""
import common102 as c
import json,csv,pickle,gzip,collections,numpy as np

def main():
 p=c.verify();owner=c.module('owner102',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;native=collections.defaultdict(dict)
 for r in csv.DictReader((c.a.OUT/'tracking/mining/CLEAR_matches.csv').open()):
  if r['variant']=='V82':native[r['sequence'],int(r['frame'])][int(r['track_id'])]=int(r['gt_id'])
 rows=[];counts=collections.Counter();stats=[]
 for inp in c.a.inputs():
  seq=inp['sequence'];N=p['train_end'][seq];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};spec=next(z for z in c.V95.verify()['cache'] if z['scene']==seq)
  with np.load(spec['path']) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  easy=set()
  with gzip.open(c.a.OUT/'mining_traces'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:fr=pickle.load(h)
    except EOFError:break
    f=fr['frame'];pre={q['id']:q for q in fr['baseline_frame']['pre']}
    for group in fr['generators']['V82']:
     usedcols={r['base_selected'] for r in group['rows'] if r['base_selected'] is not None}
     for r in group['rows']:
      tr=pre[r['source']];recent=tr['recent'];ww=[owner(b,gg[ff]) for ff,b,score in recent];g=ww[0] if len(ww)==2 and ww[0] is not None and ww[0]==ww[1] else None
      if g is not None and native[seq,recent[-1][0]].get(r['source'])!=g:g=None
      labels=np.full(len(r['det_indices']),-1,np.int64)
      if g is not None:
       for j,k in enumerate(r['det_indices']):
        who=owner(dd[off[f-1]+k,:4],gg[f])
        if who is not None:labels[j]=2 if who!=g else (1 if k!=r['base_selected'] or r['teacher'][j]<=.25 else 0)
      counts['unknown_edges_excluded']+=int((labels<0).sum())
      if not (labels>=0).any():continue
      free=np.array([r['base_selected'] is None and k not in usedcols for k in r['det_indices']],bool);bucket=(g,group['stage'],(f-1)//5)
      if not ((labels==1)|(labels==2)).any():
       if bucket in easy:counts['easy_rows_capped']+=1;continue
       easy.add(bucket)
      rows.append(dict(scene=seq,frame=f,stage=group['stage'],source=r['source'],source_GT=g,pair=r['pair'],query=r['query'],teacher=r['teacher'],labels=labels,free=free,det_indices=r['det_indices'],base_selected=r['base_selected'],source_refs=[(ff,score) for ff,b,score in recent],supervised=bool(((labels>=0)&(labels<2)).any()) or bool((labels==2).all())))
  rr=[r for r in rows if r['scene']==seq];flat=np.concatenate([r['labels'] for r in rr]);stats.append(dict(scene=seq,frames=N,rows=len(rr),clear_correct=int((flat==0).sum()),uncertain_correct=int((flat==1).sum()),known_wrong=int((flat==2).sum()),free_uncertain=sum(int(((r['labels']==1)&r['free']).sum()) for r in rr),free_wrong=sum(int(((r['labels']==2)&r['free']).sum()) for r in rr)));print(stats[-1],flush=True)
 path=c.OUT/'examples.pkl';pickle.dump(dict(rows=rows),path.open('wb'),protocol=5);c.save(c.OUT/'collection.json',dict(per_scene=stats,counts=dict(counts),examples_sha256=c.sha(path),unique_training_frames=2787,generator='frozenV82only',GT_offline_only=True));c.verify()
if __name__=='__main__':main()
