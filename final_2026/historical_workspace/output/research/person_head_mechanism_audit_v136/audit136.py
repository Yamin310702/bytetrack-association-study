"""Exact frozen-score, causal decoder and branch-muting audit; no optimizer."""
import common136 as c
import sys,importlib,pickle,json,csv,collections,math
import numpy as np,torch
from torch import nn
from model135 import load as loadsplit
from model129 import load as loadwarm,Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
from features import assign
sys.modules.setdefault('numpy._core.numeric',importlib.import_module('numpy.core.numeric'))
class Muted(nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,x,s):return self.m.continuity_logit(x,s)
def main():
 p=c.verify();assert not (c.OUT/'started.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 for r in p['trained_models']+p['models']+p['warmstarts']:assert c.sha(r['path'])==r['sha256']
 c.save(c.OUT/'started.json',dict(no_training=True,settings_unchanged=True));torch.set_num_threads(1);torch.set_num_interop_threads(1)
 rawlabels=pickle.load(open(c.parent.AUDIT/'natural_audit.pkl','rb'));labelidx={(r['scene'],r['frame'],r['new_ID'],r['old_ID']):r for r in rawlabels if r['view']=='extended'};archived=list(csv.DictReader(open(c.parent.OUT/'candidate_scores.csv')));scoreidx={(r['mode'],int(r['seed']),r['scene'],int(r['frame']),int(r['new_ID']),int(r['old_ID'])):r for r in archived};rows=[];queryrows=[];checks=[];mutedchanges=[];injection=None
 modes=['V129','control','split','person_muted']
 for seq in p['scenes']:
  N=p['train_end'][seq];base={s:loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};warm={s:loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};control={s:loadsplit(next(r['path'] for r in p['trained_models'] if r['mode']=='continuity_only' and r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};split={s:loadsplit(next(r['path'] for r in p['trained_models'] if r['mode']=='split_targets' and r['seed']==s and r['scene']==seq))[0] for s in p['seeds']}
  nets={'V129':warm,'control':control,'split':split,'person_muted':{s:Muted(split[s]) for s in p['seeds']}};ad={a:{s:Adapter(base[s],nets[a][s],1.) for s in p['seeds']} for a in modes};dec={a:Decoder(ad[a],{s:p['biases'][str(s)] for s in p['seeds']}) for a in modes};outs={(a,s):[] for a in modes for s in p['seeds']};oracle=None;oracle_rows=[];oracle_taken=False
  if seq=='MOT17-11-FRCNN':oracle_adapter=Adapter(base[p['primary_seed']],split[p['primary_seed']],1.);oracle=Decoder({p['primary_seed']:oracle_adapter},{p['primary_seed']:p['biases'][str(p['primary_seed'])]})
  for fr in c.data.records(seq):
   f=fr['frame']
   if f>N:break
   qs=fr['extended'];before={a:{s:dict(d.aliases[s]) for s in p['seeds']} for a,d in dec.items()};expected={a:{s:set() for s in p['seeds']} for a in modes};traces={}
   for s in p['seeds']:
    assert before['control'][s]==before['split'][s]
    sources=sorted({x['old_ID'] for q in qs for x in q['candidates']});mat={a:np.zeros((len(qs),len(sources))) for a in modes};allow={a:np.zeros_like(mat[a],bool) for a in modes};qstats=[]
    for qi,q in enumerate(qs):
     if not q['candidates']:continue
     x=torch.tensor(q['context']);ss=torch.tensor(q['source'])
     with torch.inference_mode():
      sc,no=base[s](torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);z0=warm[s](x,ss);zk=control[s](x,ss);zc=split[s].continuity_logit(x,ss);zp=split[s].identity_logit(x);term=zp.tanh();zf=split[s](x,ss);zs={'V129':z0,'control':zk,'split':zf,'person_muted':zc};scores={a:(sc[0]-4*zz.sigmoid()).numpy() for a,zz in zs.items()}
     b=sc[0].numpy()-float(no[0])-p['biases'][str(s)];advantages={a:scores[a].astype(float)-float(no[0])-p['biases'][str(s)] for a in modes}
     assert torch.allclose(zf,zc-term,atol=1e-7)
     for j,cand in enumerate(q['candidates']):
      old=cand['old_ID'];col=sources.index(old);key=seq,f,q['new_ID'],old;audit=labelidx[key]
      for a in modes:
       al=before[a][s];allow[a][qi,col]=cand['allowed'] and q['new_ID'] not in al and q['new_ID'] not in al.values() and old not in al and old not in al.values();mat[a][qi,col]=advantages[a][j]
      if not cand['allowed']:continue
      for a,name in [('control','continuity_only'),('split','split_targets')]:assert abs(advantages[a][j]-float(scoreidx[name,s,*key]['adjusted_advantage']))<2e-6
      threshold=math.log(float(b[j])/(4-float(b[j]))) if 0<b[j]<4 else None;al=before['split'][s]
      row=dict(scene=seq,seed=s,frame=f,new_ID=q['new_ID'],old_ID=old,category=audit['category'],long_gap=audit['long_gap'],decoder_allowed=bool(allow['split'][qi,col]),new_is_alias=q['new_ID'] in al,new_is_used_source=q['new_ID'] in al.values(),source_is_alias=old in al,source_is_used_source=old in al.values(),base_advantage=float(b[j]),no_match_logit_boundary=threshold,V129_risk_logit=float(z0[j]),control_risk_logit=float(zk[j]),split_continuity_logit=float(zc[j]),person_logit=float(zp[j]),identity_term=float(term[j]),split_fused_logit=float(zf[j]),continuity_shift_vs_control=float(zc[j]-zk[j]),net_risk_shift_vs_control=float(zf[j]-zk[j]),V129_advantage=float(advantages['V129'][j]),control_advantage=float(advantages['control'][j]),split_advantage=float(advantages['split'][j]),muted_advantage=float(advantages['person_muted'][j]),direct_person_score_gain=float(advantages['split'][j]-advantages['person_muted'][j]),global_selected_control=False,global_selected_split=False)
      traces[s,qi,col]=row;rows.append(row)
     # Row-best includes an explicit no-match option0, ties deterministically by ID.
     best={}
     for a in modes:
      candidates=[(float(mat[a][qi,j]),sources[j]) for j in range(len(sources)) if allow[a][qi,j] and mat[a][qi,j]>0];best[a]=max(candidates,key=lambda z:(z[0],-z[1]))[1] if candidates else None
     qstats.append(dict(scene=seq,seed=s,frame=f,new_ID=q['new_ID'],raw_candidates=len(q['candidates']),structurally_allowed=int(sum(z['allowed'] for z in q['candidates'])),decoder_allowed=int(allow['split'][qi].sum()),best_control=best['control'],best_split=best['split'],best_muted=best['person_muted'],best_V129=best['V129']))
    for a in modes:expected[a][s]={(qs[i]['new_ID'],sources[j]) for i,j in assign(mat[a],allow[a])}
    assert expected['control'][s]==expected['split'][s]
    for (ss,qi,col),r in traces.items():
     if ss!=s:continue
     r['global_selected_control']=(r['new_ID'],r['old_ID']) in expected['control'][s];r['global_selected_split']=(r['new_ID'],r['old_ID']) in expected['split'][s]
    queryrows.extend(qstats)
   for a,d in dec.items():
    for m in ad[a].values():m.bind(qs)
    start=len(d.actions);oo=d.apply(f,fr['outputs'],qs)
    for s in p['seeds']:
     actual={(x['new_ID'],x['old_ID']) for x in d.actions[start:] if x['seed']==s};assert actual==expected[a][s];outs[a,s].extend(export(oo[s]))
   if oracle is not None:
    seed=p['primary_seed'];oracle_adapter.bind(qs)
    if f==62:
     assert not oracle_taken;al=oracle.aliases[seed];assert 17 not in al and 17 not in al.values() and 6 not in al and 6 not in al.values();assert 6 not in {int(r[1]) for r in fr['outputs']};assert any(q['new_ID']==17 and any(cand['old_ID']==6 and cand['allowed'] for cand in q['candidates']) for q in qs);al[17]=6;oracle_taken=True
    oo=oracle.apply(f,fr['outputs'],qs)[seed];oracle_rows.extend(export(oo))
  for a in modes:
   c.save(c.OUT/'actions'/a/f'{seq}.json',dict(actions=dec[a].actions,collisions=dec[a].collisions,decisions=dec[a].decisions))
  exact=0
  for s in p['seeds']:
   for a,archive in [('V129','V129'),('control','continuity_only'),('split','split_targets')]:
    root=c.parent.parent.OUT if a=='V129' else c.parent.OUT;ref=root/'tracking/train/MOT17/trackers'/f'{archive}_s{s}'/'data'/f'{seq}.txt';assert np.array_equal(np.array(outs[a,s]),np.loadtxt(ref,delimiter=',',ndmin=2));exact+=1
   a={(r['frame'],r['new_ID'],r['old_ID']) for r in dec['split'].actions if r['seed']==s};b={(r['frame'],r['new_ID'],r['old_ID']) for r in dec['person_muted'].actions if r['seed']==s}
   for typ,keys in [('muted_added',b-a),('muted_removed',a-b)]:
    for f,n,o in sorted(keys):mutedchanges.append(dict(scene=seq,seed=s,change=typ,frame=f,new_ID=n,old_ID=o,category=labelidx[seq,f,n,o]['category']))
   path=c.OUT/'counterfactual_only/person_muted'/f's{s}_{seq}.csv';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(outs['person_muted',s])
  if oracle is not None:
   seed=p['primary_seed'];arr=np.array(oracle_rows);ref=np.array(outs['V129',seed]);splitarr=np.array(outs['split',seed]);injection=dict(scene=seq,seed=seed,frame=62,new_ID=17,old_ID=6,offline_reference_action_only=True,reference_equal_entire_prefix=bool(np.array_equal(arr,ref)),original_split_equal=bool(np.array_equal(arr,splitarr)),rows=len(arr),changed_ID_rows_vs_split=int((arr[:,1]!=splitarr[:,1]).sum()),not_a_deployable_solution=True)
   path=c.OUT/'counterfactual_only/reference_action_f62.csv'
   with path.open('w',newline='') as h:csv.writer(h).writerows(oracle_rows)
  checks.append(dict(scene=seq,frames=N,factual_scene_seed_arrays_exact=exact,global_matching_reconstruction_exact=True,control_split_alias_states_and_assignments_equal=True));print('AUDIT',seq,'factual arrays exact',exact,flush=True)
 c.write(c.OUT/'candidate_mechanism.csv',rows);c.write(c.OUT/'query_mechanism.csv',queryrows);c.write(c.OUT/'person_muted_action_changes.csv',mutedchanges);c.save(c.OUT/'f62_reference_action_intervention.json',injection);c.save(c.OUT/'replay_complete.json',dict(checks=checks,factual_arrays_exact=sum(r['factual_scene_seed_arrays_exact'] for r in checks),no_training=True,all_models_frozen=True,intervention=injection));print('REFERENCE-ACTION INTERVENTION',injection,flush=True)
if __name__=='__main__':main()
