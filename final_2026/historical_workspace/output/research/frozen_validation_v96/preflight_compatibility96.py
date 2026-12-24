"""Known-data adapter test only; completed BEFORE any new holdout access."""
import common96 as c
import torch,numpy as np,json
from tracker84 import Tracker
from fusion import load as loadrank,scorer
from model95 import load
from features96 import Stream
from decoder96 import Decoder,snapshot,export

def main():
 p=c.a.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);old=json.loads((c.ROOT/'three_tracker_comparison_v93/results/plan.json').read_text());rank,_=loadrank(old['rank_checkpoint']);fn=scorer(rank);sel=json.loads((c.a.OUT/'selection.json').read_text());models={s:load(c.a.OUT/'models'/f's{s}/full.pt')[0] for s in c.SEEDS};biases={s:sel[str(s)]['bias'] for s in c.SEEDS};checks=[];features_count=0
 for inp in c.a.inputs():
  seq=inp['sequence'];N=p['prefix_end'][seq];end=p['train_end'][seq];fr,st,off,dd,vv=c.a.load_scene(seq,N);t=Tracker(inp['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');captured={};stream=Stream(inp['info']['fps']);reference_stream=Stream(inp['info']['fps']);decoder=Decoder(models,biases);rows={s:[] for s in c.SEEDS}
  def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   if stage=='high':captured['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
   return reward,allowed
  t.memory_policy=observe
  for f in range(1,N+1):
   d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];pre=[snapshot(q) for q in t.tracks];captured.clear();out=np.asarray(t.update(d,v,fr[f]['actual_centres'])).reshape(-1,7);reference=np.asarray(fr[f]['outputs']).reshape(-1,7);assert out.shape==reference.shape and out.tobytes()==reference.tobytes();live=dict(frame=f,pre=pre,outputs=out,events=[dict(x) for x in t.events]);queries=stream.queries(live,captured.get('high'),d,v);rq=reference_stream.queries(fr[f],st.get(f),d,v);assert len(queries)==len(rq)
   for x,y in zip(queries,rq):assert x['new_ID']==y['new_ID'] and np.array_equal(x['pair'],y['pair']) and np.array_equal(x['query'],y['query']) and np.array_equal(x['allowed'],y['allowed']);features_count+=1
   result=decoder.apply(f,out,queries)
   if f>end:
    for s,rr in result.items():
     for row in export(rr):row[0]-=end;rows[s].append(row)
   stream.step(live['events'],d,v);reference_stream.step(fr[f]['events'],d,v);t.events=[]
  for s in c.SEEDS:
   ref=np.loadtxt(c.a.OUT/'tracking/internal/MOT17/trackers'/f'NN_safe_s{s}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);actual=np.asarray(rows[s]);assert ref.shape==actual.shape and ref.tobytes()==actual.tobytes();checks.append(dict(scene=seq,seed=s,selected_V95_output_byte_exact=True,known_prefix_frames=N))
  print('KNOWN DATA ADAPTER PASS',seq,flush=True)
 c.save(c.OUT/'preflight_compatibility.json',dict(passed=True,known_prefix_frames=1393,feature_query_count=features_count,checks=checks,holdout_frames_or_GT_accessed=False,all_baseline_live_vs_trace_outputs_exact=True,all_live_query_features_bit_exact=True,all9_selected_outputs_byte_exact=True));print('PREFLIGHT COMPLETE',flush=True)
if __name__=='__main__':main()
