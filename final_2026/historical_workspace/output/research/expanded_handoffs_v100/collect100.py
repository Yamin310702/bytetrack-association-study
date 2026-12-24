"""GT offline only, unchanged memory labels; preserve actual rival provenance."""
import common100 as c
import numpy as np,json,csv,pickle,gzip,collections,hashlib

def main():
 p=c.verify();assert (c.OUT/'tracking/mining/CLEAR_matches.csv').exists();owner=c.module('v100_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;old=pickle.load((c.old.OUT/'examples.pkl').open('rb'));rows=[];ranks=[];seen={};rankseen=set();counts=collections.Counter();easy=set();stats=[];native=collections.defaultdict(list)
 for r in csv.DictReader((c.OUT/'tracking/mining/CLEAR_matches.csv').open()):
  native[r['sequence'],r['variant'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 def key(r):
  h=hashlib.sha256(repr((r['scene'],r['frame'],r['stage'],r['source_GT'],r['det_indices'],r['teacher_no_match'])).encode())
  for k in ['pair','query','teacher','labels','protected']:h.update(r[k].tobytes())
  return h.hexdigest()
 for r in old['rows']:
  r=dict(r,provenance=['V99_original']);seen[key(r)]=len(rows);rows.append(r)
 for r in old['ranks']:
  r=dict(r,provenance='V99_original');ranks.append(r)
 for inp in c.inputs():
  seq=inp['sequence'];N=p['train_end'][seq];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)}
  with np.load(next(x for x in c.V95.verify()['cache'] if x['scene']==seq)['path']) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  owners={}
  def own(f,k):
   if (f,k) not in owners:owners[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return owners[f,k]
  with gzip.open(c.OUT/'mining_traces'/f'{seq}.pkl.gz','rb') as fh:
   while True:
    try:fr=pickle.load(fh)
    except EOFError:break
    f=fr['frame']
    for gen,groups in fr['generators'].items():
     for group in groups:
      stage=group['stage'];labeled=[]
      for r in group['rows']:
       refs=r['high_refs'];ww=[own(ff,k) for ff,k in refs];g=ww[0] if len(ww)==2 and ww[0] is not None and ww[0]==ww[1] else None;anchor=[x for x in native[seq,gen,g] if x[0]<=refs[-1][0]] if g is not None else [];g=g if anchor and anchor[-1][1]==r['source'] else None;labels=np.array([int(g==who) if g is not None and (who:=own(f,k)) is not None else -1 for k in r['det_indices']],np.int64);prior=[x for x in native[seq,gen,g] if x[0]<f] if g is not None else [];protected=np.array([k==r['base_selected'] and y==1 and bool(prior) and prior[-1][1]==r['source'] for k,y in zip(r['det_indices'],labels)],bool);hard=(labels==0)&((r['teacher']>=max([rr for rr,y in zip(r['teacher'],labels) if y==1],default=float('inf'))-.5)|np.array([k in [r['base_selected'],r['executed_selected']] for k in r['det_indices']]));wrong=any(k==r['executed_selected'] and y==0 for k,y in zip(r['det_indices'],labels));example=dict(scene=seq,frame=f,stage=stage,source=r['source'],source_GT=g,det_indices=r['det_indices'],pair=r['pair'],query=r['query'],teacher=r['teacher'],labels=labels,protected=protected,hard=hard,teacher_no_match=r['base_selected'] is None,supervised=bool((labels==1).any() or (labels>=0).all()),teacher_wrong_selected=bool(wrong),provenance=[gen]);labeled.append(example)
       if not (labels>=0).any():counts['all_unknown_rows_excluded']+=1;continue
       signature=key(example)
       if signature in seen:
        q=rows[seen[signature]];q['hard']|=hard;q['teacher_wrong_selected']|=bool(wrong)
        if gen not in q['provenance']:q['provenance'].append(gen)
        counts['duplicates_merged']+=1;continue
       bucket=(seq,g,stage,(f-1)//5)
       if not (labels==0).any():
        if bucket in easy:counts['easy_positive_cap']+=1;continue
        easy.add(bucket)
       seen[signature]=len(rows);rows.append(example);counts['new_rows']+=1;counts['new_actual_wrong_rows']+=int(wrong)
      cols=collections.defaultdict(list)
      for r in labeled:
       for j,(k,y) in enumerate(zip(r['det_indices'],r['labels'])):
        if y>=0:cols[k].append((r,j,int(y)))
      for k,cands in cols.items():
       pos=[(r,j) for r,j,y in cands if y==1];neg=sorted([(r,j) for r,j,y in cands if y==0],key=lambda x:-x[0]['teacher'][x[1]])[:5]
       for a,i in pos:
        for b,j in neg:
         z=dict(scene=seq,frame=f,stage=stage,posp=a['pair'][i],posq=a['query'],posr=float(a['teacher'][i]),negp=b['pair'][j],negq=b['query'],negr=float(b['teacher'][j]),hard=bool(b['hard'][j]),provenance=gen);sig=hashlib.sha256(repr((seq,f,stage)).encode()+z['posp'].tobytes()+z['posq'].tobytes()+z['negp'].tobytes()+z['negq'].tobytes()).hexdigest()
         if sig not in rankseen:rankseen.add(sig);ranks.append(z)
  print('TRAINING COLLECT',seq,'rows so far',len(rows),'rival tuples',len(ranks),flush=True)
 for seq in p['scenes']:
  rr=[r for r in rows if r['scene']==seq];stats.append(dict(scene=seq,frames=p['train_end'][seq],rows=len(rr),known_positive=sum(int((r['labels']==1).sum()) for r in rr),known_negative=sum(int((r['labels']==0).sum()) for r in rr),unknown=sum(int((r['labels']<0).sum()) for r in rr),hard_negatives=sum(int(r['hard'].sum()) for r in rr),protected_prior_pairs=sum(int(r['protected'].sum()) for r in rr),executed_wrong_rows=sum(int(r['teacher_wrong_selected']) for r in rr),column_rival_pairs=sum(r['scene']==seq for r in ranks)))
 path=c.OUT/'examples.pkl';pickle.dump(dict(rows=rows,ranks=ranks),path.open('wb'),protocol=5);c.save(c.OUT/'collection.json',dict(per_scene=stats,examples_sha256=c.sha(path),counts=dict(counts),old_rows_retained=len(old['rows']),unique_training_frames=2787,trajectory_frame_visits=4*2787,no_synthetic_data=True,unknowns_not_negative=True));print(json.dumps(stats,indent=2));c.verify()
if __name__=='__main__':main()
