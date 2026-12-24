from pathlib import Path
import json,csv,collections,bisect,numpy as np
H=Path(__file__).resolve().parent;R=H.parent;P=H/'results';P.mkdir(exist_ok=True);old=R/'official_frozen_comparison_v97/results';plan=json.loads((old/'plan.json').read_text());rows=list(csv.DictReader((old/'tracking/external/CLEAR_matches.csv').open()));hits=collections.defaultdict(dict);hist=collections.defaultdict(list);sw=collections.defaultdict(set)
for r in rows:
 key=(r['sequence'],int(r['gt_id']),int(r['frame']));hits[r['variant']][key]=r;hist[r['variant'],key[:2]].append((key[2],int(r['track_id'])))
 if r['IDSW']=='True':sw[r['variant']].add(key)
for v in hist.values():v.sort()
methods=plan['methods'][1:4];summaries=[];cases=[]
for method in methods:
 seed=int(method.split('s')[-1]);extra=sw[method]-sw['Official_ByteTrack'];counts=collections.Counter();cause=collections.Counter()
 for seq in plan['selected']:
  root=old/'tracking/external/MOT17/trackers';v=np.loadtxt(root/method/'data'/f'{seq}.txt',delimiter=',',ndmin=2);b=np.loadtxt(root/'V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);assert v.shape==b.shape;mapping={(int(a[0]),int(a[1])):int(bb[1]) for a,bb in zip(v,b)};trace=json.loads((R/'frozen_validation_v96/results/decisions'/f'{seq}.json').read_text());actions=[r for r in trace['actions'] if r['seed']==seed];collisions=[r for r in trace['collisions'] if r['seed']==seed]
  for sq,g,f in sorted(extra):
   if sq!=seq:continue
   cur=hits[method][sq,g,f];hh=hist[method,(sq,g)];i=bisect.bisect_left(hh,(f,-1));pf,oldid=hh[i-1];newid=int(cur['track_id']);rawold=mapping[pf,oldid];rawnew=mapping[f,newid];ocur=hits['Official_ByteTrack'].get((sq,g,f));oh=hist['Official_ByteTrack',(sq,g)];oi=bisect.bisect_left(oh,(f,-1));op=oh[oi-1] if oi else None;anchor=[x for x in oh if x[0]<=pf];anchor=anchor[-1] if anchor else None;status='current_GT_unmatched' if ocur is None else 'first_official_match' if op is None else 'stable_since_previous_official_match' if int(ocur['track_id'])==op[1] else 'other';stable=ocur is not None and anchor is not None and int(ocur['track_id'])==anchor[1] and len({tid for ff,tid in oh if pf<=ff<=f})<=1
   inherited=(sq,g,f) in sw['V82'];cls='inherited_V82_switch' if inherited else 'V95_only_switch';counts[status]+=1;cause[cls]+=1
   case=dict(sequence=sq,seed=seed,GT=g,frame=f,previous_frame=pf,gap=f-pf,old_ID=oldid,new_ID=newid,raw_old_ID=rawold,raw_new_ID=rawnew,V82_switch_same_event=inherited,same_raw_track=rawold==rawnew,official_status=status,official_stable_across_anchor=stable,official_current_ID=int(ocur['track_id']) if ocur else None,recent_actions=[x for x in actions if pf<x['frame']<=f and (x['new_ID'] in [rawold,rawnew] or x['old_ID'] in [oldid,newid])],recent_collisions=[x for x in collisions if pf<x['frame']<=f and x['new_ID'] in [rawold,rawnew]]);cases.append(case)
 summaries.append(dict(method=method,IDSW=len(sw[method]),official_IDSW=len(sw['Official_ByteTrack']),shared=len(sw[method]&sw['Official_ByteTrack']),own_only=len(extra),official_only=len(sw['Official_ByteTrack']-sw[method]),net=len(sw[method])-len(sw['Official_ByteTrack']),official_status=dict(counts),origin=dict(cause),stable_across_anchor=sum(c['official_stable_across_anchor'] for c in cases if c['seed']==seed),V95_only_events=[list(k) for k in sorted(sw[method]-sw['V82'])]))
(P/'static_cases.json').write_text(json.dumps(cases,indent=2));(P/'static_summary.json').write_text(json.dumps(summaries,indent=2));print(json.dumps(summaries,indent=2))
