"""Independent NumPy2/SciPy verification; no Torch import."""
from pathlib import Path
import json,csv,gzip,numpy as np
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent/'five_position_mlp_v24/results';assert int(np.__version__.split('.')[0])>=2
plan=json.loads((OUT/'plan.json').read_text());inventory=json.loads((OUT/'group_inventory.json').read_text());data=np.load(OUT/'query_predictions.npz');rows=list(csv.DictReader((OUT/'query_metrics.csv').open()));max_ce=0.;checked=0;max_forward=0.
for phase in ['train','validation']:
 labels=data[phase+'_labels'];meta=np.concatenate([np.load(OUT/r['path'])['meta'] for r in inventory if r['phase']==phase]);positive=(labels==1).any(1);neg=(labels==0).any(1);groups={'ALL':np.ones(len(labels),bool),'positive':positive,'no_match':~positive,'mixed_positive_negative':positive&neg,'same_person_duplicates':(labels==1).sum(1)>1};groups.update({f'elapsed{g}':meta[:,4]==g for g in [1,2,3,4,8]})
 for name in ['Appearance','Geometry']+[f'MLP_s{s}' for s in plan['seeds']]:
  score=data[f'{phase}_{name}_score'].astype(float);no=data[f'{phase}_{name}_no'].astype(float);logits=np.concatenate([np.where(labels>=0,score,-np.inf),no[:,None]],1);den=logsumexp(logits,axis=1);num=np.where(positive,logsumexp(np.where(labels==1,score,-np.inf),axis=1),no);loss=den-num;choice=logits.argmax(1);candidate=choice<labels.shape[1];picked=np.full(len(labels),-2);picked[candidate]=labels[np.arange(len(labels))[candidate],choice[candidate]];correct=(candidate&(picked==1))|(~candidate&~positive)
  for r in rows:
   if r['phase']!=phase or r['model']!=name:continue
   mask=groups[r['subset']];assert int(mask.sum())==int(r['queries']);diff=abs(float(loss[mask].mean())-float(r['CE']));max_ce=max(max_ce,diff);assert diff<1e-6;assert int(correct[mask].sum())==int(r['correct']);assert int((mask&~positive&candidate).sum())==int(r['false_accept_no_match']);checked+=1
 for seed in plan['seeds']:
  w=np.load(OUT/f'numeric_model_s{seed}.npz');p=np.clip((data[phase+'_pair']-w['pair_mean'])/w['pair_std'],-10,10);q=np.clip((data[phase+'_query']-w['query_mean'])/w['query_std'],-10,10)
  def head(x,prefix,layers):
   for j in layers:
    x=x@w[f'{prefix}.{j}.weight'].T+w[f'{prefix}.{j}.bias']
    if j!=layers[-1]:x=np.maximum(x,0)
   return x[...,0]
  dp=head(p,'pair',[0,2,4]);dq=head(q,'query',[0,2]);expected=data[f'{phase}_MLP_s{seed}_score'];mask=labels>=0;error=max(float(np.abs((data[phase+'_prior']+dp)[mask]-expected[mask]).max()),float(np.abs(dq-data[f'{phase}_MLP_s{seed}_no']).max()));max_forward=max(max_forward,error);assert error<1e-3
# Training-only scaler via independent float64 reductions.
ps=[];qs=[]
for r in inventory:
 if r['phase']!='train' or r.get('source','').startswith('new training-only'):continue
 z=np.load(OUT/r['path']);ps.append(z['pair'][z['labels']>=0]);qs.append(z['query'])
scaler=json.loads((OUT/'scaler.json').read_text())
for key,parts in [('pair',ps),('query',qs)]:
 x=np.concatenate(parts).astype(float);mean=x.mean(0).astype(np.float32);std=np.maximum(x.std(0),.05).astype(np.float32);assert np.allclose(mean,scaler[key+'_mean'],atol=1e-7,rtol=1e-6) and np.allclose(std,scaler[key+'_std'],atol=1e-7,rtol=1e-6)
# Independent ownership labels on stored raw pre-update source/candidate boxes.
def owner(box,gt):
 if not len(gt):return None
 xy1=gt[:,2:4];xy2=xy1+gt[:,4:6];box=np.asarray(box);wh=np.maximum(np.minimum(box[2:],xy2)-np.maximum(box[:2],xy1),0);inter=wh[:,0]*wh[:,1];union=(box[2]-box[0])*(box[3]-box[1])+gt[:,4]*gt[:,5]-inter;ov=np.divide(inter,union,out=np.zeros_like(inter),where=union>0);valid=(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,4]>0)&(gt[:,5]>0);hits=np.flatnonzero((ov>=.5)&valid)
 return int(gt[hits[0],1]) if len(hits)==1 and not ((ov>=.5)&~valid).any() else None
labelgroups=0
for r in inventory:
 if r.get('source','').startswith('new training-only'):continue
 phase=r['phase'];scene=r['scene'];info=plan['training_windows' if phase=='train' else 'validation_windows'][scene];gt=np.loadtxt(Path.home()/'Downloads/MOT17/train'/scene/'gt/gt.txt',delimiter=',',ndmin=2);byf={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};original=np.load(OUT/r['path']);auditpath=OUT/'audit_groups'/Path(r['path']).name;auditnp=np.load(auditpath);assert all(original[k].shape==auditnp[k].shape and original[k].tobytes()==auditnp[k].tobytes() for k in original.files)
 with gzip.open(auditpath.with_suffix('.audit.json.gz'),'rt') as h:audit=json.load(h)
 assert len(audit)==r['groups']
 def frame_rows(f):return byf.get(info['first_original_frame']+f-1,np.empty((0,9)))
 for i,a in enumerate(audit):
  gid=a['source_GT'];assert max(a['history_frames'])<a['frame'] and a['gallery_frame']<a['frame'];assert all(owner(b,frame_rows(f))==gid for f,b in zip(a['history_frames'],a['history_boxes']));assert owner(a['gallery_box'],frame_rows(a['gallery_frame']))==gid;gr=frame_rows(a['frame']);owners=[owner(b,gr) for b in a['candidate_boxes']];labels=np.array([-1 if g is None else int(g==gid) for g in owners]);lo,hi=original['offsets'][i:i+2];assert np.array_equal(labels,original['labels'][lo:hi]);assert np.array_equal(labels,np.array(a['labels']))
  if not (labels==1).any():assert all(owner(b,gr) not in (None,gid) for b in a['all_gate_boxes'])
  labelgroups+=1
checks=dict(numpy_version=np.__version__,query_metric_rows_verified=checked,max_CE_difference=max_ce,max_neural_forward_difference=max_forward,training_only_scaler_independent=True,all_source_and_candidate_labels_independently_verified=labelgroups,audit_replay_training_tensors_byte_exact=True,unknown_not_negative_and_no_match_proof_verified=True)
extra=json.loads((OUT/'extra_label_checks.json').read_text());assert extra['all1768_new_targets_independently_verified'];checks['extra_1768_labels_separately_independently_verified']=True;checks['scaler_original_training_only_unchanged']=True
(OUT/'numeric_checks.json').write_text(json.dumps(checks,indent=2));print('INDEPENDENT ASSOCIATION CHECKS PASS',checks)
