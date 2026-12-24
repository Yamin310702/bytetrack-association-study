from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 src=(HERE.parent/'selective_gap_gate_v48/tracker.py').read_text()
 def change(a,b):
  nonlocal src
  assert src.count(a)==1,a;src=src.replace(a,b)
 change('from features import make,assign','from features import make,assign\nfrom trace_support import snapshot')
 change('        centres={} if centres is None else centres','        self.trace_before=[snapshot(t,self.gallery) for t in self.tracks];self.trace_stages=[]\n        centres={} if centres is None else centres')
 anchor='        predictions={t.id:t.filter.predict() for t in self.tracks}'
 change(anchor,'        self.trace_retained={t.id for t in self.tracks}\n'+anchor)
 anchor='        high=np.flatnonzero(d[:,4]>=cfg.high).tolist();low=np.flatnonzero((d[:,4]>=cfg.low)&(d[:,4]<cfg.high)).tolist()'
 change(anchor,'        self.trace_predictions={k:v.copy() for k,v in predictions.items()}\n'+anchor)
 change('            if not pool or not indices:return',"            trace=dict(stage=stage_name,pool=[t.id for t in pool],indices=list(indices),minimum=minimum);self.trace_stages.append(trace)\n            if not pool or not indices:return")
 change('            allowed=overlap>=minimum',"            allowed=overlap>=minimum\n            trace.update(overlap=overlap.copy(),allowed=allowed.copy())")
 change('                    dp,dq=self.scorer(pf,qf);reward[modelmask]+= (dp-dq[:,None])[modelmask]',"                    dp,dq=self.scorer(pf,qf);reward[modelmask]+= (dp-dq[:,None])[modelmask]\n                    trace.update(modelmask=modelmask.copy(),prior=appearance.copy(),pair_correction=dp.copy(),no_match=dq.copy(),cosine=cos.copy())")
 change('                pairs=assign(reward,allowed)',"                trace['reward']=reward.copy()\n                pairs=assign(reward,allowed)")
 change('            for i,j in pairs:update_track(pool[i],indices[j],stage_name,overlap[i,j])',"            trace['pairs']=[(int(i),int(j)) for i,j in pairs]\n            for i,j in pairs:update_track(pool[i],indices[j],stage_name,overlap[i,j])")
 (HERE/'trace_tracker.py').write_text(src)
if __name__=='__main__':main()
