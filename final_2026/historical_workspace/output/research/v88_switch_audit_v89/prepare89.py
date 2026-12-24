"""Read existing MOT17 metrics only; exact event accounting before replay."""
import common89 as c
import csv,collections,json
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();rr=read(c.a.OUT/'tracking/validation/CLEAR_matches.csv');by=collections.defaultdict(list)
 for r in rr:
  if r['variant']=='V82' or r['variant'].startswith('joint_'):by[r['variant'],r['sequence'],int(r['gt_id'])].append(r)
 sets=collections.defaultdict(set);events=[]
 for (method,seq,gid),rows in by.items():
  prev=None
  for r in sorted(rows,key=lambda r:int(r['frame'])):
   if r['IDSW']=='True':
    assert prev is not None and prev['track_id']!=r['track_id'];f=int(r['frame'])+p['boundaries'][seq];sets[method].add((seq,gid,f));events.append(dict(method=method,scene=seq,GT=gid,frame=f,old_ID=int(prev['track_id']),new_ID=int(r['track_id']),previous_match_frame=int(prev['frame'])+p['boundaries'][seq],match_IoU=float(r['IoU'])))
   prev=r
 base=sets['V82'];summary=[]
 for seed in p['seeds']:
  name=f'joint_s{seed}';ss=sets[name];extra=ss-base;removed=base-ss;summary.append(dict(method=name,V82_IDSW=len(base),joint_IDSW=len(ss),shared_exact_events=len(ss&base),joint_only_events=len(extra),V82_only_events=len(removed),net_extra=len(ss)-len(base),joint_only_with_V82_same_GT_event_within5=sum(any(a==s and b==g and abs(t-f)<=5 for a,b,t in base) for s,g,f in extra)))
 for e in events:
  key=e['scene'],e['GT'],e['frame'];e['joint_only_event']=e['method']!='V82' and key not in base;e['shared_exact_with_V82']=e['method']!='V82' and key in base
 c.write(c.OUT/'switch_events.csv',events);c.write(c.OUT/'event_accounting.csv',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
