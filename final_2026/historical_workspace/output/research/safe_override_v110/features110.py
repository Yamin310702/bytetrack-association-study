import numpy as np,torch
from features96 import PAIR_NAMES as P0,QUERY_NAMES as Q0
PAIR_NAMES=P0+['V95_margin','V108_margin','candidate_delta','no_match_delta','EMA_vs_last_current','EMAmin_vs_lastmin','max_abs_logscale','abs_logarea','min_new_score','min_memory_new_consistency','rival_rows_log','best_rival_margin','advantage_vs_rival','source_alias_key','source_reserved_value','new_alias_key','new_reserved_value','alias_count_log']
QUERY_NAMES=Q0+['best_V95_margin','best_V108_margin','override_positive_count_log','frame_query_count_log','alias_count_log']
def build(qs,sources,allowed,aliases,model):
 scores=[]
 for q in qs:
  with torch.inference_mode():s,n,bs,bn,dp,dn=model.components(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
  scores.append(dict(base=bs.numpy()[0]-float(bn[0]),adv=s.numpy()[0]-float(n[0]),dp=dp.numpy()[0],dn=float(dn[0])))
 result=[];values=set(aliases.values())
 for i,q in enumerate(qs):
  rows=[];score=scores[i];als=np.array([allowed[i,sources.index(r['old_ID'])] for r in q['candidates']],bool)
  for j,r in enumerate(q['candidates']):
   old=r['old_ID'];x=q['pair'][j];rivals=[]
   for ii,qq in enumerate(qs):
    if ii==i:continue
    for jj,rr in enumerate(qq['candidates']):
     if rr['old_ID']==old and allowed[ii,sources.index(old)]:rivals.append(float(scores[ii]['adv'][jj]))
   best=max(rivals) if rivals else -10.;extra=[float(score['base'][j]),float(score['adv'][j]),float(score['dp'][j]),score['dn'],float(x[1]-x[4]),float(x[2]-min(x[3],x[4])),float(np.max(np.abs(x[13:15]))),float(abs(x[13]+x[14])),float(min(x[19],x[20])),float(min(x[6],x[7])),np.log1p(len(rivals)),best,float(score['adv'][j])-best,float(old in aliases),float(old in values),float(q['new_ID'] in aliases),float(q['new_ID'] in values),np.log1p(len(aliases))];rows.append(np.r_[x,extra])
  x=np.array(rows,np.float32).reshape(-1,len(PAIR_NAMES));qa=np.r_[q['query'],float(score['base'][als].max()) if als.any() else -10.,float(score['adv'][als].max()) if als.any() else -10.,np.log1p(int((als&(score['base']<=0)&(score['adv']>0)).sum())),np.log1p(len(qs)),np.log1p(len(aliases))].astype(np.float32);assert len(qa)==len(QUERY_NAMES);result.append(dict(pair=x,query=qa,allowed=als,eligible=als&(score['base']<=0)))
 return result
