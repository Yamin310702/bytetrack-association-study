"""Offline development coverage audit; no feedback to training/selection."""
import common102 as c
import csv,collections,json

def main():
 out=[]
 for phase in ['oof','external']:
  matches=list(csv.DictReader((c.OUT/f'tracking/{phase}/CLEAR_matches.csv').open()));by=collections.defaultdict(dict)
  for r in matches:by[r['sequence'],r['variant']][int(r['frame']),int(r['gt_id'])]=int(r['track_id'])
  seqs=sorted({r['sequence'] for r in matches})
  for seq in seqs:
   for seed in c.SEEDS:
    b=by[seq,f'V95_s{seed}'];r=by[seq,f'raw_s{seed}'];lost=set(b)-set(r);gained=set(r)-set(b);out.append(dict(phase=phase,sequence=seq,seed=seed,lost_GT_frames=len(lost),gained_GT_frames=len(gained),net_FN_change=len(lost)-len(gained)))
 c.write(c.OUT/'coverage_changes.csv',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
