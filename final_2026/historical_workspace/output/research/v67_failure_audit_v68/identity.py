"""Whole-sequence identity assignment decomposition, using frozen V67 predictions."""
import boot
from boot import c,OUT
import csv,json,collections
import numpy as np
from scipy.optimize import linear_sum_assignment

def main():
 p=c.verify();n=c.module('v68_native',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=n.modules()
 with (c.OUT/'tracking/external/metrics.csv').open() as h:metrics=list(csv.DictReader(h))
 with (c.OUT/'tracking/external/CLEAR_matches.csv').open() as h:matches=list(csv.DictReader(h))
 lookup=collections.defaultdict(list)
 for r in matches:lookup[(r['variant'],r['sequence'])].append(r)
 seqs=json.loads((c.OUT/'readiness.json').read_text())['sequences'];pergt=[];pairs=[];segments=[];switches=[];checks=[]
 for seed in p['seeds']:
  for s in seqs:
   seq=s['sequence']
   for method in p['methods']:
    name=f'{method}_s{seed}';cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.DATA/'train'),TRACKERS_FOLDER=str(c.OUT/'tracking/external/MOT17/trackers'),TRACKERS_TO_EVAL=[name],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={seq:s['frames']});ds=cls(cfg);data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(name,seq),'pedestrian')
    gmap={int(r):int(o) for rr,oo in zip(data['gt_ids'],data['original_gt_ids']) for r,o in zip(rr,oo)};tmap={int(r):int(o) for rr,oo in zip(data['tracker_ids'],data['original_tracker_ids']) for r,o in zip(rr,oo)}
    cnt=np.zeros((data['num_gt_ids'],data['num_tracker_ids']),np.int64);gcount=collections.Counter();tcount=collections.Counter();pairframes=collections.defaultdict(list)
    for f,(gt,tr,sim) in enumerate(zip(data['gt_ids'],data['tracker_ids'],data['similarity_scores']),1):
     a,b=np.nonzero(sim>=.5);np.add.at(cnt,(gt[a],tr[b]),1);gcount.update(gt);tcount.update(tr)
     for i,j in zip(gt[a],tr[b]):pairframes[(int(i),int(j))].append(f)
    a,b=linear_sum_assignment(-cnt);assignment=dict(zip(a,b));globaltp=int(cnt[a,b].sum());metric=next(r for r in metrics if r['sequence']==seq and r['variant']==name);assert globaltp==int(metric['IDTP'])
    clear=collections.defaultdict(list)
    for r in lookup[(name,seq)]:clear[int(r['gt_id'])].append((int(r['frame']),int(r['track_id']),r['IDSW']=='True'))
    for i,og in gmap.items():
     j=assignment.get(i);candidates=sorted([(tmap[k],int(v)) for k,v in enumerate(cnt[i]) if v],key=lambda x:-x[1]);tp=int(cnt[i,j]) if j is not None else 0
     rr=clear[og];ids=collections.Counter(t for f,t,sw in rr);sw=sum(v for _,_,v in rr)
     pergt.append(dict(seed=seed,sequence=seq,method=method,GT=og,GT_boxes=gcount[i],global_track=tmap[j] if j is not None else None,IDTP=tp,IDFN=gcount[i]-tp,CLEAR_TP=len(rr),CLEAR_IDSW=sw,distinct_CLEAR_tracks=len(ids),best_local_overlap=max(cnt[i],default=0),candidates=json.dumps(candidates)))
     for k,v in enumerate(cnt[i]):
      if v:pairs.append(dict(seed=seed,sequence=seq,method=method,GT=og,track_id=tmap[k],overlap_frames=int(v),global_assigned=j==k,first_frame=min(pairframes[(i,k)]),last_frame=max(pairframes[(i,k)])))
     start=last=tid=None
     prevtid=None;prevf=None
     for f,t,sw in rr:
      if sw:switches.append(dict(seed=seed,sequence=seq,method=method,frame=f,GT=og,previous_track=prevtid,track_id=t,previous_matched_frame=prevf,unmatched_gap=f-prevf-1 if prevf else None))
      if tid is not None and (t!=tid or f!=last+1):segments.append(dict(seed=seed,sequence=seq,method=method,GT=og,track_id=tid,start=start,end=last,length=last-start+1));start=None
      if start is None:start=f
      last=f;tid=t;prevtid=t;prevf=f
     if tid is not None:segments.append(dict(seed=seed,sequence=seq,method=method,GT=og,track_id=tid,start=start,end=last,length=last-start+1))
    checks.append(dict(seed=seed,sequence=seq,method=method,IDTP_exact=globaltp,GT_sum=data['num_gt_dets'],IDSW_exact=sum(r['method']==method and r['seed']==seed and r['sequence']==seq for r in switches)==int(metric['IDSW'])))
    print('IDENTITY',seed,seq,method,globaltp,flush=True)
 comparisons=[]
 for r in pergt:
  if r['method']!='E4_baseline':continue
  a=next(a for a in pergt if a['method']=='adaptive_original_IoU' and all(a[k]==r[k] for k in ['seed','sequence','GT']))
  comparisons.append(dict(seed=r['seed'],sequence=r['sequence'],GT=r['GT'],GT_boxes=r['GT_boxes'],base_track=r['global_track'],adaptive_track=a['global_track'],base_IDTP=r['IDTP'],adaptive_IDTP=a['IDTP'],IDTP_delta=a['IDTP']-r['IDTP'],base_CLEAR_TP=r['CLEAR_TP'],adaptive_CLEAR_TP=a['CLEAR_TP'],base_IDSW=r['CLEAR_IDSW'],adaptive_IDSW=a['CLEAR_IDSW'],IDSW_delta=a['CLEAR_IDSW']-r['CLEAR_IDSW'],base_fragments=r['distinct_CLEAR_tracks'],adaptive_fragments=a['distinct_CLEAR_tracks']))
 for name,rows in [('global_GT',pergt),('global_pairs',pairs),('CLEAR_segments',segments),('switch_events',switches),('GT_comparison',comparisons)]:c.write(OUT/(name+'.csv'),rows)
 assert all(r['IDSW_exact'] for r in checks);c.save(OUT/'identity_checks.json',checks)
 print('IDENTITY COMPLETE',flush=True)
if __name__=='__main__':main()
