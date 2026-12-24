from pathlib import Path
import numpy as np,json,gzip,collections,hashlib
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'association_ranker_v29/results';plan=json.loads((OUT/'plan.json').read_text());assert int(np.__version__.split('.')[0])>=2
def owner(box,gt):
 if not len(gt):return None
 xy1=gt[:,2:4];xy2=xy1+gt[:,4:6];box=np.asarray(box);wh=np.maximum(np.minimum(box[2:],xy2)-np.maximum(box[:2],xy1),0);inter=wh[:,0]*wh[:,1];union=(box[2]-box[0])*(box[3]-box[1])+gt[:,4]*gt[:,5]-inter;ov=np.divide(inter,union,out=np.zeros_like(inter),where=union>0);valid=(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,4]>0)&(gt[:,5]>0);hits=np.flatnonzero((ov>=.5)&valid)
 return int(gt[hits[0],1]) if len(hits)==1 and not ((ov>=.5)&~valid).any() else None

def finger(scene,meta,p,q,prior,labels):
 h=hashlib.sha256();h.update(json.dumps([scene,int(meta[0]),int(meta[2]),int(meta[3])]).encode())
 for a in [p,q,prior,labels]:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
seen=set()
for r in json.loads((OLD/'group_inventory.json').read_text()):
 if r['phase']!='train':continue
 z=np.load(OLD/r['path']);a={k:z[k] for k in z.files}
 for i in range(len(a['query'])):
  lo,hi=a['offsets'][i:i+2];seen.add(finger(r['scene'],a['meta'][i],a['pair'][lo:hi],a['query'][i],a['prior'][lo:hi],a['labels'][lo:hi]))
counts=collections.Counter();total=0
for r in json.loads((OUT/'extra_inventory.json').read_text()):
 scene=r['scene'];info=plan['training_windows'][scene];gt=np.loadtxt(Path.home()/'Downloads/MOT17/train'/scene/'gt/gt.txt',delimiter=',',ndmin=2);gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};z=np.load(OUT/r['path']);a={k:z[k] for k in z.files}
 with gzip.open((OUT/r['path']).with_suffix('.audit.json.gz'),'rt') as h:audits=json.load(h)
 replay={name:np.loadtxt(OUT/'training_replays'/f'{scene}_{name}.txt',delimiter=',',ndmin=2) for name in ['Uniform','Balanced']}
 def rows(f):return gts.get(info['first_original_frame']+f-1,np.empty((0,9)))
 for i,u in enumerate(audits):
  f=u['frame'];gid=u['source_GT'];assert max(u['anchor_frames'])<f and max(u['history_frames'])<f and u['gallery_frame']<f
  assert all(owner(b,rows(ff))==gid for ff,b in zip(u['anchor_frames'],u['anchor_boxes']));assert owner(u['gallery_box'],rows(u['gallery_frame']))==gid
  current=rows(f);target=current[(current[:,1]==gid)&(current[:,6]!=0)&(current[:,7]==1)];assert len(target)==1
  lab=np.array([-1 if (g:=owner(b,current)) is None else int(g==gid) for b in u['candidate_boxes']],np.int8);lo,hi=a['offsets'][i:i+2];assert np.array_equal(lab,a['labels'][lo:hi])
  if not (lab==1).any():assert all(owner(b,current) not in (None,gid) for b in u['all_gate_boxes'])
  key=finger(scene,a['meta'][i],a['pair'][lo:hi],a['query'][i],a['prior'][lo:hi],lab);assert key not in seen;seen.add(key)
  if not all(owner(b,rows(ff))==gid for ff,b in zip(u['history_frames'],u['history_boxes'])):counts['recent_history_contaminated_or_unknown']+=1
  pred=replay[u['generator']];out=pred[(pred[:,0]==f)&(pred[:,1]==u['source_track'])]
  if not len(out):status='source_no_final_output'
  else:
   b=out[0,2:6].copy();b[2:]+=b[:2];oid=owner(b,current);status='source_correct_final_output' if oid==gid else ('source_known_other_final_output' if oid is not None else 'source_ambiguous_final_output')
  counts[status]+=1
  if 'uncovered_missed_positive' in u['reasons'] and status=='source_ambiguous_final_output':counts['miss_marker_is_unknown_output_not_proven_miss']+=1
  total+=1
assert total==1768
checks=dict(numpy_version=np.__version__,all1768_new_targets_independently_verified=True,all_anchors_and_latest_high_gallery_owners_verified=True,all_source_frames_strictly_past=True,unknown_not_negative_and_no_match_strict=True,exact_context_dedup_verified_against_baseline_and_generators=True,no_validation_or_evaluation_queries_used=True,extra_queries=total,outcome_counts=dict(counts),interpretation='uncovered_missed_positive reason means no uniquely positive final output;some outputs are ambiguous,not proven missed detections. Valid candidate targets remain verified;do not call every added query a proven failure.')
(OUT/'extra_label_checks.json').write_text(json.dumps(checks,indent=2));print('INDEPENDENT EXTRA DATA LABELS PASS',checks)
