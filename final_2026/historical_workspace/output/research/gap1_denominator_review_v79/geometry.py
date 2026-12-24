import boot as b
import torch,numpy as np,json,copy,configparser
from fusion import load,scorer
from assignment import iou_matrix
def xyxy(x):
 cx,cy,w,h=x[:4];w=max(w,1.);h=max(h,1.);return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
def independent_predict(x,P,F,n):
 x=x.copy();P=P.copy()
 for _ in range(n):
  h=max(float(x[3]),1.);Q=np.diag((h*np.array([.05]*4+[.00625]*4))**2);x=F@x;P=F@P@F.T+Q
 return x,P
def main():
 p=b.verify();torch.set_num_threads(1);T=b.module('v79_trace',b.V78/'trace_tracker.py').Tracker;owner=b.module('v79_owner',b.ROOT/'recovery_failure_audit_v43/labels.py').owner;targets=[r for r in b.records() if r['phase']=='comparison09_13' and r['observation_gap']==1 and r['gate_denominator']];details=[];checks=[]
 for e in p['inputs']:
  seq=e['sequence'];seed=e['seed'];info=e['info'];offset=info['first_original_frame']-1;todo=[r for r in targets if r['sequence']==seq and r['seed']==seed];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gframes={f:gt[gt[:,0]==f+offset] for f in range(1,info['validation_frames']+1)};cfg=configparser.ConfigParser();cfg.read(str(b.Path(e['GT']).parents[1]/'seqinfo.ini'));assert cfg.getint('Sequence','frameRate')==info['fps'] and cfg.getint('Sequence','imWidth')==info['width'] and cfg.getint('Sequence','imHeight')==info['height']
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  assert len(z['offsets'])==info['validation_frames']+1 and z['offsets'][0]==0 and z['offsets'][-1]==len(z['boxes']) and np.all(np.diff(z['offsets'])>=0)
  m,_=load(next(r['path'] for r in p['models'] if r['seed']==seed));t=T(info['fps'],'Learned',scorer(m),max_low_gap=4,gate_mode='baseline');posterior={};rows=[]
  for f in range(1,info['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];here=[r for r in todo if r['frame']==f];pre={}
   for r in here:
    tr=next(tr for tr in t.tracks if tr.id==r['source_track']);clone=copy.deepcopy(tr.filter);xb=tr.filter.x.tobytes();pb=tr.filter.P.tobytes();clone.predict();assert tr.filter.x.tobytes()==xb and tr.filter.P.tobytes()==pb;post=posterior[tr.id];elapsed=f-post['frame'];assert elapsed==2 and tr.last_seen==f-2;xx,PP=independent_predict(post['x'],post['P'],tr.filter.F,elapsed);assert np.max(np.abs(xx-clone.x))<1e-8 and np.max(np.abs(PP-clone.P))<1e-8;pre[tr.id]=dict(source_frame=tr.last_seen,source_box=tr.box.copy(),source_state=tr.state,raw_predicted_box=clone.box(),independent_x=xx,last_posterior_x=post['x'],state_error=float(np.max(np.abs(xx-clone.x))),covariance_error=float(np.max(np.abs(PP-clone.P))),history=[dict(frame=ff,original_frame=ff+offset,box=bb.tolist(),score=sc) for ff,bb,sc in tr.history[-5:]])
   out=t.update(d,v);rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
   for r in here:
    tid=r['source_track'];s=pre[tid];pred=t.trace_predictions[tid];expected=s['raw_predicted_box'].copy()
    if s['source_state']=='lost':center=(expected[:2]+expected[2:])/2;wh=s['source_box'][2:]-s['source_box'][:2];expected=np.r_[center-wh/2,center+wh/2]
    assert np.allclose(expected,pred,atol=1e-9,rtol=0);g=gframes[f];gr=g[(g[:,1]==r['GT'])&(g[:,6]!=0)&(g[:,7]==1)][0];gb=gr[2:6].copy();gb[2:]+=gb[:2];ov=iou_matrix([gb],d[:,:4])[0];indices=[int(k) for k in np.flatnonzero((ov>=.5)&(d[:,4]>=.1)) if owner(d[k,:4],g)==r['GT']];edge=[]
    for k in indices:
     target=d[k,:4];minimum=.3 if d[k,4]>=.6 else .5;actual=float(iou_matrix([pred],[target])[0,0]);pc=(pred[:2]+pred[2:])/2;tc=(target[:2]+target[2:])/2;pw=pred[2:]-pred[:2];tw=target[2:]-target[:2];centerfixed=np.r_[tc-pw/2,tc+pw/2];sizefixed=np.r_[pc-tw/2,pc+tw/2];edge.append(dict(det_index=k,box=target.tolist(),score=float(d[k,4]),minimum=minimum,IoU=actual,IoU_GT=float(ov[k]),center_error_WH=float(np.linalg.norm((pc-tc)/np.maximum(tw,1.))),center_fixed_IoU=float(iou_matrix([centerfixed],[target])[0,0]),size_fixed_IoU=float(iou_matrix([sizefixed],[target])[0,0]),width_ratio=float(pw[0]/tw[0]),height_ratio=float(pw[1]/tw[1]),blocked=actual<minimum))
    assert bool(edge) and all(q['blocked'] for q in edge)==r['IoU_gate_blocked'];best=max(edge,key=lambda q:q['IoU']);original=f+offset;source_original=s['source_frame']+offset;lastGT=gt[(gt[:,0]==source_original)&(gt[:,1]==r['GT'])][0];lastbox=lastGT[2:6].copy();lastbox[2:]+=lastbox[:2];details.append(dict(**r,source_frame=s['source_frame'],source_original_frame=source_original,elapsed_frames=2,elapsed_seconds=2/info['fps'],fps=info['fps'],width=info['width'],height=info['height'],source_box=s['source_box'].tolist(),raw_KF_prediction=s['raw_predicted_box'].tolist(),matching_prediction=pred.tolist(),source_state=s['source_state'],last_posterior_x=s['last_posterior_x'].tolist(),independent_predicted_x=s['independent_x'].tolist(),independent_state_error=s['state_error'],independent_covariance_error=s['covariance_error'],source_history=s['history'],GT_box=gb.tolist(),source_GT_box=lastbox.tolist(),edges=edge,best_edge=best,image_dir=str(b.Path(e['GT']).parents[1]/'img1')))
   for tr in t.tracks:
    if tr.last_seen==f:posterior[tr.id]=dict(frame=f,x=tr.filter.x.copy(),P=tr.filter.P.copy())
   t.events=[]
  ref=np.loadtxt(b.parent.V74/'results/tracking/validation_development_half/MOT17/trackers'/f'V71_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);a=np.asarray(rows);assert a.shape==ref.shape and a.tobytes()==ref.tobytes();checks.append(dict(seed=seed,sequence=seq,archive_exact=True,seqinfo_FPS_dimensions_exact=True,cache_offsets_contiguous=True,targets=len(todo)));print('GEOMETRY',seq,seed,len(todo),flush=True)
 assert len(details)==46;assert sum(r['IoU_gate_blocked'] for r in details)==24;b.save(b.OUT/'gap1_geometry.json',details);b.save(b.OUT/'geometry_checks.json',checks);b.verify()
if __name__=='__main__':main()
