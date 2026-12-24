from boot import c,OUT,OLD,NEW
import csv,json,collections
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();root=c.OUT/'tracking/validation_development_half';hits=read(root/'CLEAR_matches.csv');events=read(OUT/'events.csv');ix={(r['seed'],r['sequence'],r['method'],r['frame'],r['track_id']):r for r in events};history={};switches=[]
 for h in hits:
  method,seed=h['variant'].rsplit('_s',1)
  if method not in [OLD,NEW]:continue
  key=(seed,h['sequence'],h['gt_id']);prev=history.get((method,)+key)
  if h['IDSW']=='True':
   e=ix[(seed,h['sequence'],method,h['frame'],h['track_id'])];offset=next(r['info']['first_original_frame']-1 for r in p['inputs'] if str(r['seed'])==seed and r['sequence']==h['sequence']);switches.append(dict(seed=seed,sequence=h['sequence'],method=method,frame=int(h['frame']),original_frame=int(h['frame'])+offset,GT=int(h['gt_id']),previous_track=int(prev['track_id']),track_id=int(h['track_id']),previous_matched_frame=int(prev['frame']),unmatched_gap=int(h['frame'])-int(prev['frame'])-1,**{k:e[k] for k in ['stage','gap','source_GT','last_GT','gallery_GT','last_native_GT','target_GT','strict_identity','same_state_assignment_changed','old_det','new_det','old_reward','new_reward','score_change','column_rivals','row_candidates','old_delta','new_delta']}))
  history[(method,)+key]=h
 summary=[];extra=[];avoided=[]
 for seed in p['seeds']:
  for seq in p['comparison_scenes']:
   b={(r['frame'],r['GT']) for r in switches if r['seed']==str(seed) and r['sequence']==seq and r['method']==OLD};a={(r['frame'],r['GT']) for r in switches if r['seed']==str(seed) and r['sequence']==seq and r['method']==NEW};ex=[r for r in switches if r['seed']==str(seed) and r['sequence']==seq and r['method']==NEW and (r['frame'],r['GT']) not in b];av=[r for r in switches if r['seed']==str(seed) and r['sequence']==seq and r['method']==OLD and (r['frame'],r['GT']) not in a];extra.extend(ex);avoided.extend(av);summary.append(dict(seed=seed,sequence=seq,V66_IDSW=len(b),V69_IDSW=len(a),net=len(a)-len(b),shared=len(a&b),additional=len(a-b),avoided=len(b-a),direct_same_state_changes=sum(r['same_state_assignment_changed']=='True' for r in ex),additional_by_stage=dict(collections.Counter(r['stage'] for r in ex))))
 for name,rr in [('switch_events',switches),('additional_switches',extra),('avoided_switches',avoided)]:c.write(OUT/(name+'.csv'),rr)
 c.save(OUT/'event_summary.json',summary);print(json.dumps(summary,indent=2))
 print('ADDITIONAL EVENTS')
 for r in sorted(extra,key=lambda r:(r['seed'],r['sequence'],r['frame'])):print(json.dumps(r))
if __name__=='__main__':main()
