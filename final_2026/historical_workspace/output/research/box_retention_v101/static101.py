import common101 as c
import json,csv,collections,numpy as np
from assignment import iou_matrix

def main():
 p=c.verify();phase='external';native=list(csv.DictReader((c.a.OUT/'tracking/external/CLEAR_matches.csv').open()));hits=collections.defaultdict(dict)
 for r in native:
  if r['variant'].startswith(('V95_','raw_')):hits[r['variant']][r['sequence'],int(r['frame']),int(r['gt_id'])]=r
 cases=[];summary=[];data_root=c.Path(c.V96.verify()['data_root'])/'train'
 for seq in p['selected']:
  gt=np.loadtxt(data_root/seq/'gt/gt.txt',delimiter=',',ndmin=2)
  with np.load(c.V96.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  for seed in p['seeds']:
   base,raw,box=c.arrays(phase,seq,seed);b={k:v for k,v in hits[f'V95_s{seed}'].items() if k[0]==seq};n={k:v for k,v in hits[f'raw_s{seed}'].items() if k[0]==seq};lost=set(b)-set(n);gained=set(n)-set(b);kinds=collections.Counter()
   for sq,f,g in sorted(lost):
    gg=gt[(gt[:,0]==f)&(gt[:,1]==g)][0,2:6].copy();gg[2:]+=gg[:2];d=dd[off[f-1]:off[f]];keys={r.tobytes():i for i,r in enumerate(d)};assert len(keys)==len(d);bb=base[(base[:,0]==f)&(base[:,1]==int(b[sq,f,g]['track_id']))][0];k=keys[c.detkey(bb)];nn=raw[raw[:,0]==f];emitted={keys[c.detkey(r)] for r in nn};useful=set(np.flatnonzero(iou_matrix([gg],d[:,:4])[0]>=.5).tolist());assert k in useful
    kind='baseline_box_emitted_but_GT_unmatched' if k in emitted else 'other_useful_box_emitted_but_GT_unmatched' if useful&emitted else 'useful_box_not_emitted';kinds[kind]+=1;cases.append(dict(sequence=seq,seed=seed,frame=f,GT=g,baseline_det=k,score=float(d[k,4]),useful_detection_indices=sorted(useful),emitted_useful_indices=sorted(useful&emitted),kind=kind,GT_box=gg.tolist(),baseline_box=bb.tolist()))
   summary.append(dict(sequence=seq,seed=seed,V95_matched_V100_missed=len(lost),V100_matched_V95_missed=len(gained),net_extra_FN=len(lost)-len(gained),kinds=dict(kinds)))
 c.save(c.OUT/'FN_cases.json',cases);c.save(c.OUT/'FN_static_summary.json',summary);combined=[]
 for seed in p['seeds']:
  rr=[r for r in summary if r['seed']==seed];combined.append(dict(seed=seed,lost=sum(r['V95_matched_V100_missed'] for r in rr),gained=sum(r['V100_matched_V95_missed'] for r in rr),net_FN=sum(r['net_extra_FN'] for r in rr),kinds=dict(sum((collections.Counter(r['kinds']) for r in rr),collections.Counter()))))
 c.save(c.OUT/'FN_static_combined.json',combined);print(json.dumps(combined,indent=2))
if __name__=='__main__':main()
