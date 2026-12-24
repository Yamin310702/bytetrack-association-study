"""Reviewable GT-confirmed real selected foreign crops, with past memory evidence."""
import common100 as c
import json,csv,gzip,pickle,numpy as np,collections
p=c.verify();owner=c.module('v100_evidence_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;native=collections.defaultdict(list)
for r in csv.DictReader((c.OUT/'tracking/mining/CLEAR_matches.csv').open()):native[r['sequence'],r['variant'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
evidence=[]
for inp in c.inputs():
 seq=inp['sequence'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=p['train_end'][seq]];gg={f:gt[gt[:,0]==f] for f in range(1,p['train_end'][seq]+1)}
 with np.load(next(r for r in c.V95.verify()['cache'] if r['scene']==seq)['path']) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
 cache={}
 def own(f,k):
  if (f,k) not in cache:cache[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
  return cache[f,k]
 with gzip.open(c.OUT/'mining_traces'/f'{seq}.pkl.gz','rb') as h:
  while True:
   try:fr=pickle.load(h)
   except EOFError:break
   f=fr['frame']
   for gen,groups in fr['generators'].items():
    for group in groups:
     for r in group['rows']:
      if r['executed_selected'] is None:continue
      refs=r['high_refs'];ww=[own(ff,k) for ff,k in refs]
      if len(ww)!=2 or ww[0] is None or ww[0]!=ww[1]:continue
      g=ww[0];prior=[x for x in native[seq,gen,g] if x[0]<=refs[-1][0]]
      if not prior or prior[-1][1]!=r['source']:continue
      k=r['executed_selected'];foreign=own(f,k)
      if foreign is None or foreign==g:continue
      j=r['det_indices'].index(k);evidence.append(dict(sequence=seq,generator=gen,frame=f,stage=group['stage'],source=r['source'],memory_GT=g,current_GT=foreign,det_index=k,source_high_refs=refs,base_reward=float(r['teacher'][j]),pair_features=r['pair'][j].tolist(),query_features=r['query'].tolist(),current_detection=dd[off[f-1]+k].tolist()))
# First confirmed foreign match per memory anchor, not an assumed physical occlusion/handoff onset.
first={}
for r in evidence:
 key=(r['sequence'],r['generator'],r['source'],r['memory_GT'],r['current_GT'],tuple(tuple(z) for z in r['source_high_refs']))
 if key not in first:first[key]=r
c.save(c.OUT/'real_handoff_evidence.json',evidence);c.save(c.OUT/'handoff_evidence_summary.json',dict(selected_foreign_records=len(evidence),unique_frame_GT_detection_keys=len({(r['sequence'],r['frame'],r['memory_GT'],r['current_GT'],r['det_index']) for r in evidence}),first_per_confirmed_memory_anchor=len(first),per_generator=dict(collections.Counter(r['generator'] for r in evidence)),per_stage=dict(collections.Counter(r['stage'] for r in evidence)),scope='GT-confirmed foreign selections from real frozen policies, not synthetic swaps. Policies may repeat same underlying event. First per memory anchor is not proof of physical handoff onset; unknown crops are not counted as wrong.',first_anchor_records=list(first.values())));print('REVIEWABLE FOREIGN SELECTIONS',len(evidence),'UNIQUE FRAME/GT/DET',len({(r['sequence'],r['frame'],r['memory_GT'],r['current_GT'],r['det_index']) for r in evidence}))
