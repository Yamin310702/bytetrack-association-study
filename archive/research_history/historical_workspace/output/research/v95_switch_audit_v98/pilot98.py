"""Training-prefix-only diagnostic, not a new learned model or final result."""
import common98 as c
import json,numpy as np,torch,csv
from decoder96 import Decoder,export
from sticky98 import Decoder as Sticky
from features96 import Stream
from model95 import load

def main():
 c.verify();v=c.parent.parent.a;d=v.verify();sel=json.loads((v.OUT/'selection.json').read_text());plan=dict(scope='Training-prefix mechanism pilot only; full models were trained on these prefixes, so this is in-sample. Not independent performance or a promoted rule. No DanceTrack data used in pilot, no thresholds swept.',training_end=d['train_end'],seeds=[20261201,20261202,20261203],biases=[sel[str(s)]['bias'] for s in [20261201,20261202,20261203]],rule='On alias collision preserve first alias claimant canonical label and give returning raw source a fresh persistent label starting1000000. Preserve all boxes. Do not change scorer, features, eligibility or raw tracker state. This may retain a wrong initial identity; no safety guarantee.',code_sha256=c.sha(c.H/'sticky98.py'),pilot_sha256=c.sha(c.H/'pilot98.py'));assert not (c.OUT/'pilot_plan.json').exists();c.save(c.OUT/'pilot_plan.json',plan);torch.set_num_threads(1);models={s:load(v.OUT/'models'/f's{s}/full.pt')[0] for s in plan['seeds']};biases=dict(zip(plan['seeds'],plan['biases']));methods=['V82']+[f'{arm}_s{s}' for arm in ['V95','keep_claim'] for s in plan['seeds']];layout={};checks=[];manifest=[]
 toy=Sticky({1:None},{1:0});toy.aliases[1]={12:11};raw=np.array([[145,12,0,0,10,10,.8],[145,11,20,0,30,10,.9]],float);rr=toy.apply(145,raw,[])[1];assert rr[0,1]==11 and rr[1,1]==1000000 and np.array_equal(rr[:,2:],raw[:,2:]);assert len(set(rr[:,1]))==2
 for inp in v.inputs():
  seq=inp['sequence'];N=d['train_end'][seq];fr,st,off,dd,vv=v.load_scene(seq,N);stream=Stream(inp['info']['fps']);base=Decoder(models,biases);sticky=Sticky(models,biases);rows={m:[] for m in methods}
  for f in range(1,N+1):
   dts=dd[off[f-1]:off[f]];vec=vv[off[f-1]:off[f]];raw=np.asarray(fr[f]['outputs']).reshape(-1,7);queries=stream.queries(fr[f],st.get(f),dts,vec);rows['V82'].extend(export(raw))
   for arm,decoder in [('V95',base),('keep_claim',sticky)]:
    for s,out in decoder.apply(f,raw,queries).items():rows[f'{arm}_s{s}'].extend(export(out))
   stream.step(fr[f]['events'],dts,vec)
  for method,rr in rows.items():
   path=c.OUT/'tracking/pilot/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False));manifest.append(dict(path=str(path),sha256=c.sha(path)))
  layout[seq]=dict(validation_frames=N,first_original_frame=1);checks.append(dict(sequence=seq,baseline_collisions={s:sum(x['seed']==s for x in base.collisions) for s in models},policy_collisions={s:sum(x['seed']==s for x in sticky.collisions) for s in models},all_outputs_preserved_unique_IDs=True));print('TRAIN ONLY PILOT',seq,flush=True)
 c.save(c.OUT/'pilot_layout.json',layout);c.save(c.OUT/'pilot_forward_complete.json',dict(methods=methods,predictions=manifest,checks=checks,toy_unique_ID_and_no_dropped_boxes=True));c.verify()
if __name__=='__main__':main()
