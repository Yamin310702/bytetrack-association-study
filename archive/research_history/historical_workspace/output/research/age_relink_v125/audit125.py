"""Offline-only event/action explanation after locked selection."""
import common125 as c
import numpy as np,json,csv,pickle,gzip,bisect,collections
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];labels=c.module('labels125',c.ROOT/'recovery_failure_audit_v43/labels.py');action_rows=[];veto_rows=[];queries_by_scene={}
 for seq in p['scenes']:
  inp=next(x for x in p['inputs'] if x['sequence']==seq);fps=inp['info']['fps'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt={f:gt[gt[:,0]==f] for f in range(1,p['train_end'][seq]+1)}
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'].copy();d=z['boxes'].copy()
  lookup={}
  with gzip.open(c.OUT/'query_diagnostics'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:r=pickle.load(h)
    except EOFError:break
    lookup[r['frame']]=r
  queries_by_scene[seq]=lookup
  def owner(ref):
   f,k=ref;return labels.owner(d[off[f-1]+k,:4],gt[f])
  for arm in ['control']+list(p['configs']):
   actions=json.loads((c.OUT/'decoder_actions'/arm/f'{seq}.json').read_text())['actions']
   for a in actions:
    z=lookup[a['frame']];qs=z['stock'] if arm=='control' or p['configs'][arm]['seconds']==1. else z['extended'];q=next(q for q in qs if q['new_ID']==a['new_ID']);r=next(r for r in q['candidates'] if r['old_ID']==a['old_ID']);so=[owner(ref) for ref in r['high_refs'][-2:]];ta=[owner(ref) for ref in q['new_refs']]
    source=so[0] if len(so)==2 and so[0] is not None and len(set(so))==1 else None;target=ta[0] if len(ta)==2 and ta[0] is not None and len(set(ta))==1 else None;label='unknown' if source is None or target is None else ('consistent_person' if source==target else 'different_person')
    gap=r['gap_frames'] if 'gap_frames' in r else int(round(float(r['x'][15])*fps))-1
    action_rows.append(dict(scene=seq,arm=arm,seed=a['seed'],frame=a['frame'],new_ID=a['new_ID'],old_ID=a['old_ID'],gap_frames=gap,extended_source=gap>fps,crop_consistency=label))
    if arm=='control':
     for guarded in p['eligible']:
      qq=next(q for q in z['guarded'][guarded] if q['new_ID']==a['new_ID']);rr=next((r for r in qq['candidates'] if r['old_ID']==a['old_ID']),None)
      veto_rows.append(dict(scene=seq,guard=guarded,seed=a['seed'],frame=a['frame'],new_ID=a['new_ID'],old_ID=a['old_ID'],baseline_crop_consistency=label,vetoed=rr is None or not rr['allowed']))
 summary=[]
 for arm in ['control']+list(p['configs']):
  for seed in p['seeds']:
   rr=[r for r in action_rows if r['arm']==arm and r['seed']==seed];summary.append(dict(arm=arm,seed=seed,actions=len(rr),extended_source_actions=sum(r['extended_source'] for r in rr),**{k:sum(r['crop_consistency']==k for r in rr) for k in ['consistent_person','different_person','unknown']}))
 veto_summary=[]
 for arm in p['eligible']:
  for seed in p['seeds']:
   rr=[r for r in veto_rows if r['guard']==arm and r['seed']==seed];veto_summary.append(dict(arm=arm,seed=seed,baseline_actions=len(rr),vetoed=sum(r['vetoed'] for r in rr),vetoed_consistent_person=sum(r['vetoed'] and r['baseline_crop_consistency']=='consistent_person' for r in rr)))
 c.write(c.OUT/'action_crop_audit.csv',action_rows);c.write(c.OUT/'baseline_action_vetoes.csv',veto_rows);c.write(c.OUT/'action_summary.csv',summary);c.save(c.OUT/'audit_complete.json',dict(action_summary=summary,veto_summary=veto_summary,GT_offline_only=True,selection_locked_before_audit=True,limits='CropconsistencyisnotproofcorrecthistoricalID;unknown/mixedstaysunknown. Guardvetoesarefororiginalsame-querybaselineactions,notcounterfactualfuturealiasstate. Noparameterschanged.'));print(json.dumps(dict(actions=summary,vetoes=veto_summary),indent=2))
if __name__=='__main__':main()
