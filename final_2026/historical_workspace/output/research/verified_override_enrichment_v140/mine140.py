"""Mine actual guard-override positives after strict canonical-prior verification."""
import common140 as c
import torch,numpy as np,pickle,gzip,json,collections
from model137 import load as loadfrozen
from model95 import load as loadbase
from features139 import frame_features
def one_query(q,base,frozen,bias):
 with torch.inference_mode():
  sc,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);x=torch.tensor(q['context'])[None];s=torch.tensor(q['source'])[None];z=frozen.continuity_logit(x,s);person=frozen.identity_logit(x);prior=sc-4*z.sigmoid();fused=sc-4*(z-person.tanh()).sigmoid();a0=(prior-no[:,None]-bias).numpy()[0];af=(fused-no[:,None]-bias).numpy()[0];t=person.tanh().numpy()[0];risk=z.sigmoid().numpy()[0]
 E=np.array([r['allowed'] for r in q['candidates']],bool);top0=sorted([0.]+[float(a0[j]) for j in np.flatnonzero(E)],reverse=True);topf=sorted([0.]+[float(af[j]) for j in np.flatnonzero(E)],reverse=True);max0=top0[0];maxf=topf[0];ix0=next((j for j in np.flatnonzero(E) if float(a0[j])==max0),-1);ixf=next((j for j in np.flatnonzero(E) if float(af[j])==maxf),-1);extra=[]
 for j in range(len(E)):
  b0=top0[1] if j==ix0 and len(top0)>1 else max0;bf=topf[1] if j==ixf and len(topf)>1 else maxf;v0=float(a0[j]);vf=float(af[j]);extra.append([v0,vf,float(t[j]),float(risk[j]),v0-b0,vf-bf,v0,vf])
 X=np.c_[q['context'],np.array(extra,np.float32).reshape(-1,8)].astype(np.float32);return X,E,a0,af
def main():
 p=c.verify();assert not (c.OUT/'enrichment_lock.json').exists();lock=json.loads((c.OUT/'verified_pool_lock.json').read_text());torch.set_num_threads(1);files=[];summary=[]
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held));frozen,_=loadfrozen(next(r['path'] for r in p['trained_models'] if r['seed']==seed and r['scene']==held));groups=collections.defaultdict(lambda:dict(positive=[],negative=[]));scored=0;verified_feature_checks=0
   for file in lock['files']:
    seq=file['scene']
    if seq==held:continue
    assert c.sha(file['path'])==file['sha256'];checked=False
    with gzip.open(file['path'],'rb') as h:
     while True:
      try:q=pickle.load(h)
      except EOFError:break
      if not q['candidates']:continue
      X,E,A0,Af=one_query(q,base,frozen,p['biases'][str(seed)]);scored+=1
      if not checked:
       standard=frame_features(dict(extended=[q]),base,frozen,p['biases'][str(seed)],{})[0];assert np.array_equal(X,standard['features']);assert np.array_equal(E,standard['E']);checked=True;verified_feature_checks+=1
      y=q['verified_labels'];scope=E&(A0<=0)&(Af>0);pos=np.flatnonzero(scope&(y==1));assert len(pos)<=1;neg=np.flatnonzero(E&(A0<=0)&(y==0));key=seq,float(q['gap_seconds'])
      def row(j):return dict(scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=q['candidates'][j]['old_ID'],case='dropout:'+q['case'],features=X[j].copy(),A0=float(A0[j]),Af=float(Af[j]),actual_scope=bool(scope[j]),label=int(y[j]),reason=q['verified_reasons'][j],hard_negative=bool(y[j]==0),domain='canonical_dropout',target_GT=q['target_GT'],prior_raw_ID=q['prior_raw_ID'],source_frame=q['source_frame'],gap=q['gap'],gap_seconds=q['gap_seconds'],source_refs=q['source_refs'][j],high_refs=q['high_refs'][j],new_refs=q['new_refs'],gap_handoff=q['gap_handoff'][j],priority=q['priority'])
      sortedneg=sorted(neg,key=lambda j:(not scope[j],-float(Af[j]),q['candidates'][j]['old_ID']))[:2]
      if len(pos):groups[key]['positive'].append(dict(priority=q['priority'],target_GT=q['target_GT'],rows=[row(int(pos[0]))]+[row(int(j)) for j in sortedneg]))
      elif any(scope[j] for j in neg):groups[key]['negative'].append(dict(priority=q['priority'],rows=[row(int(j)) for j in sortedneg]))
   selected=[];available=0
   for (seq,gap),group in groups.items():
    available+=len(group['positive']);pergt=collections.Counter();chosen=0
    for query in sorted(group['positive'],key=lambda r:r['priority']):
     if chosen>=16:break
     if pergt[query['target_GT']]>=2:continue
     selected.extend(query['rows']);pergt[query['target_GT']]+=1;chosen+=1
    for query in sorted(group['negative'],key=lambda r:r['priority'])[:16]:selected.extend(query['rows'])
   assert held not in {r['scene'] for r in selected};assert all(r['A0']<=0 for r in selected);assert all(r['Af']>0 and r['old_ID']==r['prior_raw_ID'] and not r['gap_handoff'] and r['reason']=='verified_canonical_prior_dropout' for r in selected if r['label']==1)
   path=c.OUT/'enrichment'/f's{seed}_{held}.pkl';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('wb') as h:pickle.dump(selected,h,protocol=5)
   stat=dict(seed=seed,held_scene=held,queries_scored=scored,feature_equivalence_checks=verified_feature_checks,available_verified_actual_scope_positive_queries=available,selected_positive_edges=sum(r['label']==1 for r in selected),selected_unsafe_edges=sum(r['label']==0 for r in selected),selected_actual_scope_unsafe=sum(r['label']==0 and r['actual_scope'] for r in selected),unique_positive_GT_keys=len({(r['scene'],r['target_GT']) for r in selected if r['label']==1}));summary.append(stat);files.append(dict(seed=seed,held_scene=held,path=str(path),sha256=c.sha(path),fit_scenes=[r['scene'] for r in p['inputs'] if r['scene']!=held]));c.save(c.OUT/'enrichment_partial.json',dict(files=files,summary=summary));print('MINE',seed,held,'safe actual overrides',stat['selected_positive_edges'],'unsafe',stat['selected_unsafe_edges'],flush=True)
 c.write(c.OUT/'enrichment_summary.csv',summary);c.save(c.OUT/'enrichment_lock.json',dict(files=files,summary=summary,all_positives_actual_guard_scope=True,all_positives_canonical_prior_verified=True,whole_held_video_excluded=True,domain='simulation_not_natural'))
if __name__=='__main__':main()

