"""Offline native-switch comparison: new coverage can expose ID discontinuity."""
import common102 as c
import csv,collections,json,argparse

def main(phase):
 raw=list(csv.DictReader((c.OUT/f'tracking/{phase}/CLEAR_matches.csv').open()));groups=collections.defaultdict(list)
 for r in raw:groups[r['sequence'],r['variant']].append(r)
 details=[];sums=[]
 for seq in sorted({r['sequence'] for r in raw}):
  for seed in c.SEEDS:
   b=groups[seq,f'V95_s{seed}'];a=groups[seq,f'raw_s{seed}'];key=lambda r:(int(r['frame']),int(r['gt_id']));bm={key(r):r for r in b};am={key(r):r for r in a};bs={key(r) for r in b if r['IDSW'] in ['True','1']};ns={key(r) for r in a if r['IDSW'] in ['True','1']};add=ns-bs;remove=bs-ns;counter=collections.Counter()
   for f,g in sorted(add):
    current=am[f,g];prev=[r for r in a if int(r['gt_id'])==g and int(r['frame'])<f];prev=max(prev,key=lambda r:int(r['frame'])) if prev else None;kind='new_GT_coverage_exposes_ID_discontinuity' if (f,g) not in bm else 'switch_on_GT_frame_also_matched_by_V95';counter[kind]+=1;details.append(dict(phase=phase,sequence=seq,seed=seed,frame=f,GT=g,kind=kind,raw_ID=int(current['track_id']),raw_previous_ID=int(prev['track_id']) if prev else None,raw_previous_frame=int(prev['frame']) if prev else None,V95_current_ID=int(bm[f,g]['track_id']) if (f,g) in bm else None,interpretation='Native identity-transition diagnostic,not proof of the exact causal neural decision; track ID numbers are model-specific.'))
   sums.append(dict(phase=phase,sequence=seq,seed=seed,introduced_IDSW_events=len(add),removed_IDSW_events=len(remove),net_IDSW=len(add)-len(remove),**counter))
 c.write(c.OUT/f'{phase}_extra_switches.csv',details);c.save(c.OUT/f'{phase}_switch_summary.json',sums);print(json.dumps(sums,indent=2))
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);main(q.parse_args().phase)
