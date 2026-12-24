"""GT is used only offline AFTER the selection lock for descriptive auditing."""
import common124 as c
import numpy as np,csv,json,collections
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];labels=c.module('labels124',c.ROOT/'recovery_failure_audit_v43/labels.py');events=read(c.OUT/'EMA_events.csv');writes=[];summary=[]
 for seq in p['scenes']:
  inp=next(x for x in p['inputs'] if x['sequence']==seq);gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt={f:gt[gt[:,0]==f] for f in range(1,p['train_end'][seq]+1)}
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  for arm in p['configs']:
   hist=collections.defaultdict(list)
   for e in events:
    if e['scene']!=seq or e['arm']!=arm or e['kind']=='no_EMA_write':continue
    f=int(e['frame']);k=int(e['det_index']);tid=int(e['track_id']);box=dd[off[f-1]+k,:4];owner=labels.owner(box,gt[f]);old=hist[tid][-2:];source=old[-1] if len(old)==2 and old[-1] is not None and old[-1]==old[-2] else None
    label='initialization' if e['kind']=='first_sample_initialization' else ('unknown' if owner is None or source is None else ('consistent_person' if owner==source else 'different_person'))
    writes.append(dict(scene=seq,arm=arm,frame=f,source=tid,det=k,kind=e['kind'],source_recent_high_person=source,current_person=owner,crop_relation=label,beta=e['beta'],confidence_trust=e['confidence_trust'],overlap_fraction=e['overlap_fraction']));hist[tid].append(owner)
 for arm in p['configs']:
  rr=[r for r in writes if r['arm']==arm]
  for lab in ['initialization','consistent_person','different_person','unknown']:
   aa=[r for r in rr if r['crop_relation']==lab];b=[float(r['beta']) for r in aa if r['beta']!=''];summary.append(dict(arm=arm,crop_relation=lab,write_records=len(aa),mean_beta=sum(b)/len(b) if b else None,overlap_above_030=sum(float(r['overlap_fraction'])>.3 for r in aa)))
 matches=read(c.OUT/'tracking/train/CLEAR_matches.csv');changes=[]
 for arm in p['configs']:
  for s in p['seeds']:
   bb=[r for r in matches if r['variant']==f'control_s{s}'];nn=[r for r in matches if r['variant']==f'{arm}_s{s}'];key=lambda r:(r['sequence'],int(r['frame']),int(r['gt_id']));base={key(r) for r in bb};cur={key(r) for r in nn};bs={key(r) for r in bb if r['IDSW']=='True'};ns={key(r) for r in nn if r['IDSW']=='True'}
   changes.append(dict(arm=arm,seed=s,lost_GT_frame_matches=len(base-cur),gained_GT_frame_matches=len(cur-base),removed_baseline_switch_keys=len(bs-ns),new_switch_keys=len(ns-bs),baseline_IDSW=len(bs),new_IDSW=len(ns)))
 c.write(c.OUT/'EMA_crop_audit.csv',writes);c.write(c.OUT/'EMA_crop_summary.csv',summary);c.write(c.OUT/'event_changes.csv',changes);c.save(c.OUT/'audit_complete.json',dict(GT_offline_only=True,selection_locked_before_audit=True,write_summary=summary,event_changes=changes,limits='Compare current uniquely-owned crop with last2eligiblehigh crop owners on THAT trajectory, notGTpersonidentityofEMAmixture/notproofhistoricalIDcorrectness. Unknown/mixed staysunknown. OverlapfractionnotGTocclusion. RawintegerIDsnotcomparableacrossdivergedarms. Countsareframeobservations,notindependentpeople;newSWkeysnotautomaticallywrongpersonlinks. No settingschanged.'));print(json.dumps(changes,indent=2))
if __name__=='__main__':main()
