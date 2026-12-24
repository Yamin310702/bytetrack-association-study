"""Retrospective all-frame audit. GT used only offline; no predictions altered."""
from pathlib import Path
import json,csv,hashlib,statistics
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';SOURCE=HERE.parent/'independent_dancetrack_v35/results';OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[20261201,20261202,20261203];METHODS=['IoU_KF']+[f'V31_rollout_data_s{s}' for s in SEEDS]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def iou(a,b):
 wh=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0);inter=wh.prod(-1);area=np.maximum(a[:,2:]-a[:,:2],0).prod(-1);other=np.maximum(b[:,2:]-b[:,:2],0).prod(-1);union=area[:,None]+other[None,:]-inter;return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def frag_events(gt,matched,output_counts,n):
 # Mirror CLEAR state, including its empty-frame early-continue behavior.
 previous=set();seen=set();events=[]
 for f in range(1,n+1):
  ix=np.flatnonzero(gt[:,0]==f)
  if not len(ix) or not output_counts[f]:continue
  current={int(gt[k,1]) for k in ix if matched[k]>=0}
  for g in sorted(current-previous):
   if g in seen:events.append((f,g))
   seen.add(g)
  previous=current
 return events

def main():
 plan=json.loads((SOURCE/'holdout_plan.json').read_text());ready=json.loads((SOURCE/'readiness.json').read_text());metrics=list(csv.DictReader((SOURCE/'metrics.csv').open()));data={};index={};matches={m:{} for m in METHODS};switches={m:{} for m in METHODS};counts={m:{} for m in METHODS}
 for s in ready['sequences']:
  seq=s['sequence'];g=np.loadtxt(Path(plan['local_dataset_root'])/'val'/seq/'gt/gt.txt',delimiter=',',ndmin=2);assert len(g)==s['GT_rows'] and (g[:,6:8]==1).all();g=g[np.lexsort((g[:,1],g[:,0]))];boxes=g[:,2:6].copy();boxes[:,2:]+=boxes[:,:2];data[seq]=(s,g,boxes);index[seq]={(int(row[0]),int(row[1])):k for k,row in enumerate(g)}
  for m in METHODS:matches[m][seq]=np.full(len(g),-1,np.int64);switches[m][seq]=np.zeros(len(g),bool);counts[m][seq]=np.zeros(s['frames']+1,np.int64)
 with (SOURCE/'CLEAR_matches.csv').open() as f:
  for r in csv.DictReader(f):
   m=r['method']
   if m not in METHODS:continue
   seq=r['sequence'];k=index[seq][int(r['frame']),int(r['gt_id'])];assert matches[m][seq][k]<0;matches[m][seq][k]=int(r['track_id']);switches[m][seq][k]=r['IDSW']=='True'
 with (SOURCE/'frame_audit.csv').open() as f:
  for r in csv.DictReader(f):
   if r['method'] in METHODS:counts[r['method']][r['sequence']][int(r['frame'])]=int(r['TP'])+int(r['FP'])
 rows=[];loss_rows=[];event_rows=[];coverage_rows=[];frame_rows=[];fn_categories=['no_cached_box','box_exists_no_covering_output','covering_output_CLEAR_unmatched']
 for seq,(s,g,gb) in data.items():
  n=s['frames'];z=np.load(SOURCE/'cache'/f'{seq}.npz');assert sha(SOURCE/'cache'/f'{seq}.npz')==json.loads((SOURCE/'cache'/f'{seq}.json').read_text())['sha256'];exists=np.zeros(len(g),bool);maxiou=np.zeros(len(g));bestdet=np.full(len(g),-1,np.int64);oracle=0;output_cover={m:np.zeros(len(g),bool) for m in METHODS};outputs={}
  for m in METHODS:
   p=SOURCE/'trackers'/m/'data'/f'{seq}.txt';assert sha(p)==json.loads(p.with_suffix('.json').read_text())['prediction_sha256'];a=np.loadtxt(p,delimiter=',',ndmin=2);a[:,4:6]+=a[:,2:4];outputs[m]=a
  for f in range(1,n+1):
   ix=np.flatnonzero(g[:,0]==f);lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];ov=iou(gb[ix],d[:,:4]);allowed=ov>=.5
   if len(d) and len(ix):exists[ix]=allowed.any(1);maxiou[ix]=ov.max(1);bestdet[ix]=ov.argmax(1);a,b=linear_sum_assignment(-(allowed.astype(float)+1e-6*ov));capacity=int(allowed[a,b].sum())
   else:capacity=0
   oracle+=capacity
   for m in METHODS:
    a=outputs[m];o=a[a[:,0]==f];output_cover[m][ix]=(iou(gb[ix],o[:,2:6])>=.5).any(1) if len(o) else False;hit=matches[m][seq][ix]>=0;assert hit.sum()<=capacity and np.all(~hit|exists[ix]);frame_rows.append(dict(method=m,sequence=seq,frame=f,GT=len(ix),no_cached_box=int((~exists[ix]).sum()),detector_max_cardinality_TP=capacity,TP=int(hit.sum()),FN=int((~hit).sum())))
  coverage_rows.append(dict(sequence=seq,GT=len(g),GT_with_cached_box=int(exists.sum()),GT_without_cached_box=int((~exists).sum()),detector_max_cardinality_TP=oracle,detector_cardinality_shortfall=len(g)-oracle))
  frag={}
  for m in METHODS:
   ref=next(r for r in metrics if r['method']==m and r['sequence']==seq);hit=matches[m][seq]>=0;assert int((~hit).sum())==int(ref['FN']) and int(switches[m][seq].sum())==int(ref['IDSW']);frag[m]=set(frag_events(g,matches[m][seq],counts[m][seq],n));assert len(frag[m])==int(ref['Frag']),(m,seq,len(frag[m]),ref['Frag'])
   cats=np.where(~exists,'no_cached_box',np.where(output_cover[m],'covering_output_CLEAR_unmatched','box_exists_no_covering_output'));r=dict(sequence=seq,method=m,FN=int((~hit).sum()),IDSW=int(ref['IDSW']),Frag=len(frag[m]))
   for cat in fn_categories:r[cat]=int(((~hit)&(cats==cat)).sum())
   assert sum(r[c] for c in fn_categories)==r['FN'];rows.append(r)
  basehit=matches['IoU_KF'][seq]>=0
  for seed,m in zip(SEEDS,METHODS[1:]):
   hit=matches[m][seq]>=0;lost=basehit&~hit;gain=~basehit&hit;assert int(lost.sum()-gain.sum())==int((~hit).sum()-(~basehit).sum());assert exists[lost|gain].all()
   cats=np.where(output_cover[m],'covering_output_CLEAR_unmatched','box_exists_no_covering_output');rr=dict(sequence=seq,seed=seed,baseline_matched_V31_missed=int(lost.sum()),V31_matched_baseline_missed=int(gain.sum()),net_FN_increase=int(lost.sum()-gain.sum()),Frag_increase=len(frag[m])-len(frag['IoU_KF']),IDSW_increase=int(switches[m][seq].sum()-switches['IoU_KF'][seq].sum()),V31_only_frag_events=len(frag[m]-frag['IoU_KF']),baseline_only_frag_events=len(frag['IoU_KF']-frag[m]))
   for cat in fn_categories[1:]:rr['lost_'+cat]=int((lost&(cats==cat)).sum())
   loss_rows.append(rr)
   for typ,mask in [('lost',lost),('gain',gain)]:
    for k in np.flatnonzero(mask):event_rows.append(dict(sequence=seq,seed=seed,type=typ,frame=int(g[k,0]),gt_id=int(g[k,1]),baseline_track=int(matches['IoU_KF'][seq][k]),V31_track=int(matches[m][seq][k]),best_cached_det=int(bestdet[k]),max_cached_IoU=float(maxiou[k]),covering_output=bool(output_cover[m][k])))
   for f,identity in sorted(frag[m]-frag['IoU_KF']):event_rows.append(dict(sequence=seq,seed=seed,type='V31_only_frag',frame=f,gt_id=identity,baseline_track=int(matches['IoU_KF'][seq][index[seq][f,identity]]),V31_track=int(matches[m][seq][index[seq][f,identity]]),best_cached_det=-1,max_cached_IoU='',covering_output=True))
  dump={};
  for m in METHODS:dump[m+'_track']=matches[m][seq];dump[m+'_IDSW']=switches[m][seq]
  (OUT/'ledger').mkdir(exist_ok=True);np.savez_compressed(OUT/'ledger'/f'{seq}.npz',GT=g,exists=exists,max_cached_IoU=maxiou,best_cached_det=bestdet,**dump);print('AUDITED',seq,flush=True)
 for name,rr in [('FN_categories',rows),('paired_losses_gains',loss_rows),('events',event_rows),('detection_coverage',coverage_rows),('frame_coverage',frame_rows)]:write(OUT/f'{name}.csv',rr)
 totals=[]
 for seed in SEEDS:
  rr=[r for r in loss_rows if r['seed']==seed];totals.append(dict(seed=seed,**{k:sum(r[k] for r in rr) for k in rr[0] if k not in ['sequence','seed']}))
 means={k:statistics.mean(r[k] for r in totals) for k in totals[0] if k!='seed'};ranks=[]
 for seq in data:
  rr=[r for r in loss_rows if r['sequence']==seq];ranks.append(dict(sequence=seq,**{k:statistics.mean(r[k] for r in rr) for k in ['net_FN_increase','Frag_increase','IDSW_increase','baseline_matched_V31_missed','V31_matched_baseline_missed']}))
 # Predeclare deep explanatory scenes from top positive regression in each metric, not a best seed.
 selected=[]
 for key in ['net_FN_increase','Frag_increase','IDSW_increase']:
  candidate=max(ranks,key=lambda r:(r[key],r['sequence']))
  if candidate[key]>0 and candidate['sequence'] not in selected:selected.append(candidate['sequence'])
 summary=dict(scope='Retrospective posthoc error audit of original19;no training/tuning or new accuracy claim',sequences=19,frames=18990,GT=sum(r['GT'] for r in coverage_rows),shared_GT_without_cached_box=sum(r['GT_without_cached_box'] for r in coverage_rows),shared_detector_cardinality_shortfall=sum(r['detector_cardinality_shortfall'] for r in coverage_rows),seed_totals=totals,paired_seed_mean=means,deep_scenes=selected,deep_seed=SEEDS[0],deep_selection_rule='Union of scene with largest positive mean FN,Frag,IDSW regression;fixed firstseed20261201;explanatory,not representative/confirmation',box_coverage_threshold=.5,cache_floor=.1,coverage_does_not_guarantee_recoverability=True,Frag_mirrors_evaluator_emptyframe_logic=True)
 write(OUT/'scene_regressions.csv',ranks);(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
