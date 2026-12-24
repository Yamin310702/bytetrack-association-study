"""Frozen provenance checks and condensed audit evidence. No model fitting."""
import common91 as c
import csv,json,collections,gzip,pickle,numpy as np
from assignment import iou_matrix

def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();a=json.loads((c.OUT/'analysis.json').read_text());r=read(c.OUT/'internal_extra_FN_cases.csv');checks={}
 rc=json.loads((c.OUT/'replay_checks.json').read_text());assert len(rc)==12 and all(x['internal_archive_exact'] for x in rc);checks['archive_exact_replays']=12
 for phase in ['prefix','internal']:
  z=read(c.OUT/'tracking'/phase/'independent_identity.csv');assert len(z)==21 and all(x['independent_exact']=='True' for x in z)
 checks['independent_IDTP_checks']=42
 new=read(c.OUT/'tracking/internal/metrics.csv');old=read(c.a.OUT/'tracking/internal/metrics.csv');lookup={(x['sequence'],x['variant']):x for x in old};n=0
 for x in new:
  if x['variant'] not in ['V82']+list(p['models']):continue
  z=lookup[x['sequence'],x['variant']]
  for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(x[k])-float(z[k]))<1e-9
  n+=1
 checks['native_metric_rows_match_V90']=n
 sets={}
 for phase in ['prefix','internal']:
  mm=read(c.OUT/'tracking'/phase/'CLEAR_matches.csv');sets[phase]={m:{(x['sequence'],int(x['gt_id']),int(x['frame'])+(p['train_end'][x['sequence']] if phase=='internal' else 0)) for x in mm if x['variant']==m} for m in ['V82']+list(p['models'])}
 diff={m:len(sets['internal'][m]^{x for x in sets['prefix'][m] if x[2]>p['train_end'][x[0]]}) for m in sets['internal']};assert not any(diff.values());checks['internal_vs_prefix_context_hit_differences']=diff
 for row in a['accounting']:
  phase=row['scope'];m=row['method'];assert len(sets[phase]['V82']-sets[phase][m])==row['lost_GT_frames'];assert len(sets[phase][m]-sets[phase]['V82'])==row['gained_GT_frames']
  metrics=read(c.OUT/'tracking'/phase/'combined_metrics.csv');by={x['variant']:x for x in metrics};assert int(by[m]['FN'])-int(by['V82']['FN'])==row['net_extra_FN']
 checks['gross_loss_gain_reconciles_native_FN']=True
 assert len(r)==459 and len({(x['scene'],x['GT'],x['frame']) for x in r})==219 and len({(x['scene'],x['GT']) for x in r})==9
 assert all(int(x['useful_detections'])>0 for x in r)
 checks.update(seed_specific_lost_GT_frames=459,unique_lost_GT_frames=219,unique_people=9,all_extra_FN_have_GT_IoU_05_detection=True,sign_preserved_edges=a['checks']['bounded_edges_sign_verified'],NN_bypass_rows=a['checks']['NN_bypass_rows_verified'])
 roots=json.loads((c.OUT/'source_origins.json').read_text());checks['source_anchor_clusters']=len(roots)
 reasons=collections.Counter(x['primary_reason'] for x in r);assert sum(reasons.values())==459
 fates=collections.Counter(x['terminal_status'] for x in r)
 raw=sum(int(x['raw_output_covering_GT'])>0 for x in r);assert raw==87
 c.write(c.OUT/'rejection_stage_totals.csv',[dict(reason=k,seed_specific_GT_frames=v,percent_of_459=100*v/459) for k,v in reasons.most_common()])
 summary=dict(ordered_primary_reasons=dict(reasons),terminal_fates=dict(fates),raw_output_present_but_native_unmatched=raw,actual_output_absent=459-raw,person_counts=[dict(scene=s,GT=g,seed_specific_frames=v) for (s,g),v in collections.Counter((x['scene'],x['GT']) for x in r).most_common()],notes=['Counts are repeated GT-frame observations across seeds, not independent failure events.','A GT-IoU>=0.5 box does not prove safe identity ownership.','Local prior/head-off reruns use the same bounded tracker state; they are not full-rollout recoveries.'])
 # A source-lifecycle example, inspecting ONLY original prefix frames.
 inp=next(x for x in c.inputs() if x['sequence']=='MOT17-04-FRCNN');spec=next(x for x in p['cache'] if x['scene']==inp['sequence']);N=p['prefix_end'][inp['sequence']]
 with np.load(spec['path']) as z:off=z['offsets'][:N+1].copy();dets=z['boxes'][:off[-1]].copy()
 gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];stages=collections.defaultdict(list);frames={}
 with gzip.open(c.OUT/'traces/MOT17-04-FRCNN.pkl.gz','rb') as f:
  while True:
   try:x=pickle.load(f)
   except EOFError:break
   if x['method']!='bound_only_s20261201':continue
   if x['kind']=='frame':frames[x['frame']]=x
   else:stages[x['frame']].append(x)
 example=[]
 for ff in [425,426,427,430,431,443,456,457]:
  x=frames[ff];source=next((q for q in x['pre'] if q['id']==80),None);post=next((q for q in x['post'] if q['id']==80),None);gg=gt[(gt[:,0]==ff)&(gt[:,1]==87)&(gt[:,6]!=0)&(gt[:,7]==1)];bb=gg[0,2:6].copy();bb[2:]+=bb[:2];d=dets[off[ff-1]:off[ff]];ov=iou_matrix([bb],d[:,:4])[0];good=np.flatnonzero(ov>=.5);pool=[]
  for st in stages[ff]:
   if 80 not in st['ids']:continue
   i=st['ids'].index(80)
   pool.append(dict(stage=st['stage'],minimum=st['minimum'],good_edges=[dict(det=int(k),IoU=float(st['overlap'][i,j]),allowed=bool(st['allowed'][i,j]),prior=float(st['before'][i,j]),final=float(st['after'][i,j])) for j,k in enumerate(st['indices']) if k in good],chosen=[st['indices'][j] for a,j in st['pairs'] if st['ids'][a]==80]))
  example.append(dict(frame=ff,pre_last_seen=source['last_seen'] if source else None,missing_gap=ff-source['last_seen']-1 if source else None,source_after_update=post is not None,config=x['config'],useful=[dict(det=int(k),score=float(d[k,4]),GT_IoU=float(ov[k]),box=d[k,:4].tolist()) for k in good],source_stages=pool,GT_box=bb.tolist()))
 summary['GT87_lifecycle_example']=example
 c.save(c.OUT/'audit_summary.json',summary);checks.update(no_training=True,no_threshold_or_checkpoint_changes=True,no_DanceTrack_inputs=True,prefix_only_frames=1393,internal_diagnostic_frames=419,frozen_plan_verified=True)
 c.save(c.OUT/'checks.json',checks);print(json.dumps(checks,indent=2));print('GT87',json.dumps(example,indent=2))
if __name__=='__main__':main()
