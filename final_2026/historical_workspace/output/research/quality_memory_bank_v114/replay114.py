import common114 as c
import numpy as np,torch,json,csv,time,collections
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load
from bank114 import Bank
sizes=c.module('v114_sizes',c.ROOT/'final_three_tracker_comparison_v113/replay113.py').retained_bytes

def ms():return time.perf_counter_ns()/1e6

def main(phase):
 p=c.verify();assert not (c.OUT/f'{phase}_started.json').exists();selection=None
 if phase=='external':
  selection=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];configs={selection['config'] or p['diagnostic_default']:c.CONFIGS[selection['config'] or p['diagnostic_default']]}
 else:configs=c.CONFIGS
 c.save(c.OUT/f'{phase}_started.json',dict(GT_runtime=False,plan_sha256=c.sha(c.OUT/'plan.json'),selection_sha256=c.sha(c.OUT/'selection.json') if selection else None));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);times=[];memory=[];manifest=[];actions=[];stats=[];writes=[];layout={};checks=[]
 for seq in p['training_scenes'] if phase=='train' else p['comparison_scenes']:
  fps,N,off,dd,vv,frames=c.scene(phase,seq);models={s:load(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==(seq if phase=='train' else None)))[0] for s in c.SEEDS};states={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in models.items()};stream=Stream(fps);banks={k:Bank(fps,**z) for k,z in configs.items()};policies=['V95']+list(configs);decoders={(name,s):Decoder({s:models[s]},{s:p['biases'][str(s)]}) for name in policies for s in c.SEEDS};rows={'V82':[]}|{f'{name}_s{s}':[] for name,s in decoders};modified=collections.Counter()
  for fr,hi in frames:
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);now=ms();queries=stream.queries(fr,hi,d,v);queryms=ms()-now;qmap={'V95':queries};buildms={'V95':0.};stepms={};decms={};changes={}
   order=list(banks);shift=f%max(1,len(order));order=order[shift:]+order[:shift]
   for name in order:
    now=ms();bank=banks[name];bank.prepare(queries,d,v);qmap[name]=bank.modify(queries,stream,f);buildms[name]=ms()-now
   order=list(decoders);shift=f%len(order);order=order[shift:]+order[:shift]
   for name,s in order:
    de=decoders[name,s];before=len(de.actions);now=ms();out=de.apply(f,raw,qmap[name])[s];decms[name,s]=ms()-now;rows[f'{name}_s{s}'].extend(export(out))
    assert np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]]) and len(set(out[:,1]))==len(out)
    for act in de.actions[before:]:
     q=next(q for q in qmap[name] if q['new_ID']==act['new_ID']);src=next(r for r in q['candidates'] if r['old_ID']==act['old_ID']);refs=q.get('bank_refs',{}).get(act['old_ID']);actions.append(dict(phase=phase,scene=seq,method=f'{name}_s{s}',**act,birth=q['birth'],new_refs=q['new_refs'],source_high_refs=src['high_refs'],memory_refs=refs or src['high_refs'],bank_used=bool(refs)))
   rows['V82'].extend(export(raw));now=ms();stream.step(fr['events'],d,v);sharedstep=ms()-now
   for name,bank in banks.items():now=ms();bank.step(fr['events'],d,v,f);stepms[name]=ms()-now
   stepms['V95']=0.
   for name,s in decoders:
    dt=queryms+buildms[name]+decms[name,s]+sharedstep+stepms[name];times.append(dict(phase=phase,scene=seq,frame=f,method=f'{name}_s{s}',in_summary=f>10,query_count=len(queries),pair_count=sum(len(q['candidates']) for q in queries),query_ms=queryms,bank_features_ms=buildms[name],decoder_ms=decms[name,s],stream_step_ms=sharedstep,bank_step_ms=stepms[name],relink_total_ms=dt))
   if f==1 or f%100==0 or f==N:
    for name,s in decoders:
     core={'stream':stream,'aliases':decoders[name,s].aliases};bank=banks.get(name)
     if bank:core['bank']=dict(entries=bank.entries,good=bank.good,capacity=bank.capacity)
     memory.append(dict(phase=phase,scene=seq,frame=f,method=f'{name}_s{s}',relink_retained_bytes=sizes(core),bank_IDs=len(bank.entries) if bank else 0,bank_vectors=sum(len(h) for h in bank.entries.values()) if bank else 0,aliases=len(decoders[name,s].aliases[s])))
  for method,rr in rows.items():
   path=c.OUT/f'tracking/{phase}/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,all_V82_boxes_preserved=True));manifest.append(dict(path=str(path),sha256=c.sha(path)));baseline_exact=None
   if method.startswith('V95_'):
    s=int(method.split('_s')[-1]);ref=c.old.OUT/f'tracking/oof_train/MOT17/trackers/NN_s{s}_b{p["biases"][str(s)]}/data/{seq}.txt' if phase=='train' else c.prev.parent.OUT/f'tracking/external/MOT17/trackers/V95_s{s}/data/{seq}.txt';original=np.loadtxt(ref,delimiter=',',ndmin=2);got=np.asarray(rr);assert original.shape==got.shape and original.tobytes()==got.tobytes(),(phase,seq,method,'baseline');baseline_exact=True
   checks.append(dict(scene=seq,method=method,all_boxes_preserved=True,no_duplicate_ID=True,baseline_archive_exact=baseline_exact))
  for name,bank in banks.items():stats.append(dict(phase=phase,scene=seq,policy=name,**dict(bank.stats),retained_IDs=len(bank.entries),retained_vectors=sum(len(x) for x in bank.entries.values())));writes.extend(dict(phase=phase,scene=seq,policy=name,**r) for r in bank.writes)
  assert all(all(torch.equal(v,states[s][k]) for k,v in m.state_dict().items()) for s,m in models.items());layout[seq]=dict(validation_frames=N,first_original_frame=1);print('V114',phase,seq,N,'baseline3seeds EXACT; policies',list(configs),flush=True)
 c.write(c.OUT/f'{phase}_runtime.csv',times);c.write(c.OUT/f'{phase}_memory.csv',memory);c.save(c.OUT/f'{phase}_actions.json',actions);c.save(c.OUT/f'{phase}_bank_stats.json',stats);c.save(c.OUT/f'{phase}_bank_writes.json',writes);c.save(c.OUT/f'{phase}_methods.json',list(rows));c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(files=manifest,checks=checks,GT_runtime=False,all_model_weights_buffers_unchanged=True,selection_locked_before_comparison=phase=='external'));c.verify()
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['train','external'],required=True);main(a.parse_args().phase)
