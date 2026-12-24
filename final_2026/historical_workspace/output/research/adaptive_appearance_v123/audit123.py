"""Offline descriptive audit, after selection and frozen native evaluation."""
import common123 as c
import numpy as np,csv,json,gzip,pickle,collections
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];labels=c.module('labels123',c.ROOT/'recovery_failure_audit_v43/labels.py');rows=[];examples=[]
 for seq in p['scenes']:
  inp=next(x for x in p['inputs'] if x['sequence']==seq);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt={f:gt[gt[:,0]==f] for f in range(1,p['train_end'][seq]+1)}
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  with gzip.open(c.OUT/'changed_decisions'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:r=pickle.load(h)
    except EOFError:break
    f=r['frame'];d=dd[off[f-1]:off[f]];before=set(map(tuple,r['baseline_selected']));after=set(map(tuple,r['actual_selected']));pre={q['id']:q for q in r['pre']}
    for kind,pairs in [('added',after-before),('removed',before-after)]:
     for tid,k in sorted(pairs):
      q=pre[tid];owners=[labels.owner(b,gt[ff]) for ff,b,s in q['recent']];old=owners[-1] if len(owners)>=2 and owners[-1] is not None and owners[-1]==owners[-2] else None;new=labels.owner(d[k,:4],gt[f]);lab='unknown' if old is None or new is None else ('consistent_person' if old==new else 'different_person');i=r['ids'].index(tid);j=r['indices'].index(k)
      row=dict(scene=seq,arm=r['arm'],frame=f,stage=r['stage'],category=kind,source=tid,det=k,weight=float(r['weights'][i,j]),cosine=float(r['cos'][i,j]),before_reward=float(r['before'][i,j]),after_reward=float(r['after'][i,j]),source_person=old,target_person=new,crop_consistency=lab)
      rows.append(row)
      if r['arm']==p['diagnostic_default'] and len(examples)<6:examples.append(dict(**row,box=d[k,:4].tolist(),image=str(c.source.Path(inp['images'])/f'{f:06d}.jpg')))
 summary=[]
 for arm in p['configs']:
  for kind in ['added','removed']:
   rr=[r for r in rows if r['arm']==arm and r['category']==kind];cc=collections.Counter(r['crop_consistency'] for r in rr);summary.append(dict(arm=arm,category=kind,pairs=len(rr),**{k:cc[k] for k in ['consistent_person','different_person','unknown']},rejected_now_positive=sum(r['before_reward']<=0<r['after_reward'] for r in rr),positive_now_rejected=sum(r['before_reward']>0>=r['after_reward'] for r in rr)))
 matches=read(c.OUT/'tracking/train/CLEAR_matches.csv');events=[]
 for arm in p['configs']:
  for s in p['seeds']:
   bb=[r for r in matches if r['variant']==f'control_s{s}'];nn=[r for r in matches if r['variant']==f'{arm}_s{s}'];key=lambda r:(r['sequence'],int(r['frame']),int(r['gt_id']));base={key(r) for r in bb};cur={key(r) for r in nn};bs={key(r) for r in bb if r['IDSW']=='True'};ns={key(r) for r in nn if r['IDSW']=='True'}
   events.append(dict(arm=arm,seed=s,lost_GT_frame_matches=len(base-cur),gained_GT_frame_matches=len(cur-base),removed_baseline_switch_keys=len(bs-ns),new_switch_keys=len(ns-bs),baseline_IDSW=len(bs),new_IDSW=len(ns)))
 c.write(c.OUT/'changed_pair_audit.csv',rows);c.write(c.OUT/'crop_consistency_summary.csv',summary);c.write(c.OUT/'event_changes.csv',events);c.save(c.OUT/'illustration_examples.json',examples);c.save(c.OUT/'audit_complete.json',dict(summary=summary,event_changes=events,GT_offline_only=True,selection_locked_before_audit=True,scope='Crop consistency not historicalIDcorrectness;unknown/mixed staysunknown. Same-state stagecounterfactuals notwholebaselinepaths. New switchkeys notautomaticallywrongpersonmatches. No settings changed.'));print(json.dumps(events,indent=2))
if __name__=='__main__':main()
