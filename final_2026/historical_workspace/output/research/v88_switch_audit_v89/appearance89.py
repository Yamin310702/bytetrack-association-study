"""Post-hoc diagnostics only: GT box truncation and two oracle head-input interventions.
Not a tracker rule, not training, not a new performance evaluation.
"""
import common89 as c
import torch,numpy as np,json,csv,types
from model82 import load
from infer82 import letterbox,decode
from memory84 import normalized,candidate_group
from net88 import token,tensors,load as loadjoint
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=load(c.a.verify()['checkpoint']);illustrations=json.loads((c.OUT/'illustrations.json').read_text());full=c.a.b.b.c.verify()['full_inputs'];out=[];boundary=[]
 for inp in full:
  seq=inp['sequence'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);z=np.load(next(x['path'] for x in p['inputs'] if x['scene']==seq));cases=[r for r in csv.DictReader((c.OUT/'extra_switch_cases.csv').open()) if r['scene']==seq]
  # Resolution is read from an allowed MOT image, not inferred from GT coordinates.
  _,_,tr=letterbox(c.a.b.Path(inp['images'])/'000001.jpg');W,H=tr['w'],tr['h']
  for r in cases:
   f=int(r['first_useful_frame']);gid=int(r['GT']);b=gt[(gt[:,0]==f)&(gt[:,1]==gid)][0,2:6].copy();b[2:]+=b[:2];clip=b.copy();clip[[0,2]]=clip[[0,2]].clip(0,W);clip[[1,3]]=clip[[1,3]].clip(0,H);frac=float(np.maximum(clip[2:]-clip[:2],0).prod()/max(float((b[2:]-b[:2]).prod()),1e-12));boundary.append(dict(case=r['case'],GT_box_outside_image=frac<1-1e-9,GT_box_visible_area_fraction=frac,primary=r['primary_first_rejection']))
  for e in [e for e in illustrations if e['case_data']['scene']==seq]:
   r=e['case_data'];q=e['query'];assert q['gap']==0;f=q['frame'];m,_=loadjoint(p['checkpoints'][r['method']]['path'],base);sourcebox=np.array(q['source_box']);lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];bank=[]
   for s in q['bank']:
    ll,hh=z['offsets'][s['frame']-1:s['frame']+1];bb=z['boxes'][ll:hh];kk=np.flatnonzero((bb[:,:4]==s['box']).all(1));assert len(kk)==1;bank.append(dict(**s,vector=normalized(z['reid'][ll+kk[0]].copy())))
   tt=types.SimpleNamespace(appearance_bank={q['track_id']:bank},frame=f,fps=inp['info']['fps']);qq=types.SimpleNamespace(id=q['track_id'],box=sourcebox,last_seen=q['last_seen']);indices=np.flatnonzero(d[:,4]>=.6).tolist() if q['stage']=='high' else np.flatnonzero((d[:,4]>=.1)&(d[:,4]<.6)).tolist();pred={q['track_id']:np.array(q['prediction'])};g=candidate_group(tt,qq,indices,d,v,pred);assert g is not None;k=q['prior_choice'];pos=g['indices'].index(k);br={a['det_index']:a['prior_reward'] for a in q['candidates']};oldf=q['last_seen']
   with torch.inference_mode():
    _,oldx,oldtr=letterbox(c.a.b.Path(inp['images'])/f'{oldf:06d}.jpg');raw=base.detector(oldx);past=base.features[0].detach().clone();ll,hh=z['offsets'][oldf-1:oldf+1];assert np.array_equal(decode(raw,oldtr),z['boxes'][ll:hh]);oldroi,_=token(past,[sourcebox],oldtr)
    _,curx,tr=letterbox(c.a.b.Path(inp['images'])/f'{f:06d}.jpg');raw=base.detector(curx);cur=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d);currentroi,norm=token(cur,[sourcebox],tr)
   bpred=pred[q['track_id']];rr=dict(**{k:g[k] for k in ['memory','quality','candidates','geometry']},old_roi=oldroi[0].numpy(),current_roi=currentroi[0].numpy(),norm=norm[0].numpy(),dt=(f-oldf)/tt.fps,gap=0,source_box=sourcebox,kf_centre=(bpred[:2]+bpred[2:])/2,prediction_wh=bpred[2:]-bpred[:2],candidate_boxes=d[g['indices'],:4],base_reward=np.array([br.get(k,0.) for k in g['indices']],np.float32),allowed=np.array([g['geometry'][i,0]>=(.3) for i,k in enumerate(g['indices'])]))
   # Determine gate from logged exact masks, avoiding float32 threshold-boundary changes.
   logged={a['det_index']:a['allowed'] for a in q['candidates']};rr['allowed']=np.array([logged.get(k,False) for k in g['indices']]);x=tensors([rr])
   with torch.inference_mode():o=m(**x)
   a=next(a for a in q['candidates'] if a['det_index']==k);assert abs(float(o['residual'][0,pos])-a['residual_delta'])<1e-5,(r['case'],float(o['residual'][0,pos]),a['residual_delta']);assert abs(float(o['no_match'][0])-q['no_match_residual'])<1e-5
   same=[i for i,who in enumerate(q['slot_owners']) if who==r['GT']];assert same;slot=same[-1];xx={key:value.clone() for key,value in x.items()};xx['candidates'][0,pos]=xx['memory'][0,slot]
   with torch.inference_mode():oracle=m(**xx)
   before=float(a['prior_reward']+.25*float(o['residual'][0,pos]));after=float(a['prior_reward']+.25*float(oracle['residual'][0,pos]));rawcos=(x['memory'][0,:len(bank)]@x['candidates'][0,pos]).tolist();out.append(dict(case=r['case'],frame=f,GT=r['GT'],old_ID=q['track_id'],det_index=k,exact_original_residual_reconstruction=True,original_prior_reward=a['prior_reward'],original_final_reward=before,original_raw_memory_cosines=rawcos,oracle='Replace only this candidate OSNet vector INSIDE THE NEW HEAD with latest uniquely same-GT bank vector. Hold original prior reward, geometry, motion tokens, bank and other candidates fixed. This uses GT provenance and is not deployable.',oracle_slot_frame=bank[slot]['frame'],oracle_final_reward=after,oracle_positive_edge=after>0,not_a_full_assignment_or_rollout=True))
 c.write(c.OUT/'boundary_diagnostics.csv',boundary);c.save(c.OUT/'appearance_input_diagnostics.json',dict(selected_cases=out,boundary_seed_specific_cases=len(boundary),outside_image_cases=sum(r['GT_box_outside_image'] for r in boundary),outside_image_primary_head_cases=sum(r['GT_box_outside_image'] and r['primary']=='head_changes_prior_correct_assignment' for r in boundary),primary_head_cases=sum(r['primary']=='head_changes_prior_correct_assignment' for r in boundary),not_causal_proof_of_truncation=True,no_tuning_or_training=True,no_DanceTrack_inputs=True));print(json.dumps(out,indent=2));c.verify()
if __name__=='__main__':main()
