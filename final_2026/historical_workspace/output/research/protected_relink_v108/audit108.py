"""Training-only identity semantics. These are diagnostics, never runtime features."""
import common108 as c
import pickle,json,torch,numpy as np,collections
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load as load_old
from model108 import load,tensors,loss
p=c.verify();rows=pickle.load((c.OUT/'examples.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in rows};refs={r['seed']:load_old(r['path'])[0] for r in p['teacher_models']};bias={r['seed']:r['bias'] for r in p['teacher_models']};torch.set_num_threads(1);oldactions=[]
for inp in c.a.inputs():
 seq=inp['sequence'];stream=Stream(inp['info']['fps']);de=Decoder(refs,bias)
 with np.load(c.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
 for fr,high in c.frames('oof',seq):
  f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);q=stream.queries(fr,high,d,v);out=de.apply(f,raw,q);stream.step(fr['events'],d,v)
 oldactions.extend(dict(method=f'V95_s{r["seed"]}',scene=seq,**r) for r in de.actions)
c.save(c.OUT/'training_V95_actions.json',oldactions)
new=json.loads((c.OUT/'oof_actions.json').read_text());details=[];summaries=[]
for r in oldactions+new:
 q=idx[r['scene'],r['frame'],r['new_ID']];j=q['candidate_IDs'].index(r['old_ID']);details.append(dict(method=r['method'],scene=r['scene'],frame=r['frame'],new_ID=r['new_ID'],old_ID=r['old_ID'],reason=q['reasons'][j],label=int(q['labels'][j]),advantage=r['advantage']))
for method in sorted({r['method'] for r in details}):
 rr=[r for r in details if r['method']==method];cnt=collections.Counter(r['reason'] for r in rr);seed=int(method.split('_s')[1].split('_')[0]);ref=[r for r in details if r['method']==f'V95_s{seed}'];key=lambda r:(r['scene'],r['frame'],r['new_ID'],r['old_ID']);actual={key(r) for r in rr};saferef={key(r) for r in ref if r['label']==1};wrongref={key(r) for r in ref if r['reason']=='different_person'};summaries.append(dict(method=method,accepted=len(rr),reasons=dict(cnt),V95_verified_correct_links=len(saferef),same_correct_decisions_retained=len(saferef&actual),V95_wrong_person_links=len(wrongref),same_wrong_person_decisions_rejected=len(wrongref-actual)))
c.write(c.OUT/'training_action_semantics.csv',details);c.save(c.OUT/'training_action_summary.json',summaries)
# All full and OOF checkpointers: data/norm isolation and gradient provenance.
checks=[]
for s in p['seeds']:
 for held in p['scenes']+[None]:
  path=c.OUT/'models'/f's{s}'/('full.pt' if held is None else f'oof/{held}.pt');m,d=load(path);fitting=[r for r in rows if held is None or r['scene']!=held];from model95 import norm
  expected=norm(fitting);assert all(np.array_equal(x,y) for x,y in zip(expected,d['norm']));assert d['teacher_sha256']==c.sha(d['teacher_path']);checks.append(dict(seed=s,held_scene=held,normalization_fit_scenes_only=True,teacher_sha_exact=True))
c.save(c.OUT/'normalization_checks.json',checks);print(json.dumps(summaries,indent=2));c.verify()
