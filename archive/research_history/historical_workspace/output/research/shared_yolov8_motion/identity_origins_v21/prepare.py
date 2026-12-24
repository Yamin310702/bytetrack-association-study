"""Offline inspection selection from frozen V20 training-only histories."""
from pathlib import Path
import sys,json,csv,collections,hashlib
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'assignment_rivalry_v20/results';OUT=HERE/'results';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE.parent/'assignment_rivalry_v20'));from analyze import owner,DATA
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
    with p.open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    plan0=json.loads((OLD/'plan.json').read_text());rivals=list(csv.DictReader((OLD/'rivals.csv').open()));units=[];births=[];drifts=[];sources={};frames={}
    for scene in plan0['scenes']:
        root=OLD/scene;history=json.loads((root/'history.json').read_text());gt=np.loadtxt(DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};n=json.loads((root/'complete.json').read_text())['frames'];sources[scene]={k:digest(root/k) for k in ['history.json','detections.npz','centres.json','outputs.csv']};sources[scene]['gt_sha256']=digest(DATA/scene/'gt/gt.txt')
        labels={tid:[owner(h['box'],gts[h['frame']]) for h in hist] for tid,hist in history.items()};episodes={}
        for tid,hist in history.items():
            previous=None;ee=[]
            for i in range(1,len(hist)):
                a,b=labels[tid][i-1:i+1]
                if a['kind']=='person' and b['kind']=='person' and a['owner']==b['owner'] and b['owner']!=previous:
                    ee.append(dict(track_id=int(tid),old_stable_GT=previous,new_stable_GT=b['owner'],first_observation=hist[i-1]['frame'],established_frame=hist[i]['frame'],previous_observation_frame=hist[i-2]['frame'] if i>=2 else None,previous_observation_owner=labels[tid][i-2]['owner'] if i>=2 else None));previous=b['owner']
            episodes[tid]=ee
        seen_pairs={}
        for r in [r for r in rivals if r['scene']==scene and r['winner_category']=='same_person_duplicate']:
            a,b=int(r['query_track']),int(r['winner_track']);key=(int(r['source_GT']),*sorted([a,b]));seen_pairs.setdefault(key,[]).append(r)
        for (gid,a,b),rr in seen_pairs.items():
            ta,tb=history[str(a)][0]['frame'],history[str(b)][0]['frame'];older,newer=sorted([a,b],key=lambda t:(history[str(t)][0]['frame'],t));bf=history[str(newer)][0]['frame'];sf=min(int(r['frame']) for r in rr)
            births.append(dict(scene=scene,GT_person=gid,older_track=older,newer_track=newer,older_birth_frame=history[str(older)][0]['frame'],newer_birth_frame=bf,simultaneous_birth=ta==tb,newer_birth_owner=labels[str(newer)][0]['owner'],newer_birth_owner_kind=labels[str(newer)][0]['kind'],first_competition_frame=sf,query_events=len(rr)))
            units.extend([(scene,f) for f in [bf,bf+1,sf]])
        # Assign each drift query to the most recent established identity episode known at its source frame.
        groups={}
        for r in [r for r in rivals if r['scene']==scene and r['winner_category']=='identity_drift']:
            tid=r['winner_track'];sourceframe=int(r['frame'])-int(r['winner_elapsed']);available=[e for e in episodes[tid] if e['established_frame']<=sourceframe];assert available
            e=available[-1];assert e['new_stable_GT']==int(r['source_GT']);key=(tid,e['established_frame']);groups.setdefault(key,dict(episode=e,rows=[]))['rows'].append(r)
        for (tid,ef),g in groups.items():
            e=g['episode'];rr=g['rows'];first=min(int(r['frame']) for r in rr);anchor=episodes[tid][0]['new_stable_GT'];row=dict(scene=scene,**e,anchor_GT=anchor,first_competition_frame=first,query_events=len(rr));drifts.append(row)
            units.extend([(scene,f) for f in [e['first_observation'],e['established_frame'],e['previous_observation_frame'],first] if f is not None])
        frames[scene]=sorted({x for s,f in units if s==scene for x in range(max(1,f-1),min(n,f+1)+1)})
    write(OUT/'duplicate_pairs.csv',births);write(OUT/'drift_episodes.csv',drifts)
    plan=dict(task='Diagnose duplicate origins and first reliable identity-drift transitions for V20 rivalry subset; no training/rule changes',scenes=plan0['scenes'],sources=sources,checkpoint=plan0['source_checkpoint'],checkpoint_sha256=plan0['checkpoint_sha256'],source_V20_summary_sha256=digest(OLD/'summary.json'),source_V20_rivals_sha256=digest(OLD/'rivals.csv'),critical_frames=frames,duplicate_unordered_pairs=len(births),unique_newer_births=len({(r['scene'],r['newer_track']) for r in births}),drift_episodes=len(drifts),duplicate_query_events=sum(r['query_events'] for r in births),drift_query_events=sum(r['query_events'] for r in drifts),selection='Offline GT selects inspection frames/labels only. Cached detections/centres replayed unchanged, no GT to tracker. Entire outputs must equal V20.',limitations='Subset of repeated training events, not complete error inventory. Stable-owner transition requires two successive observations; unknown ownership prevents exact onset attribution. Cached centres valid only on unchanged replay; cannot use for altered-tracker performance trials.')
    assert plan['duplicate_query_events']==235 and plan['drift_query_events']==62
    target=OUT/'plan.json'
    if target.exists():assert json.loads(target.read_text())==plan
    else:target.write_text(json.dumps(plan,indent=2))
    print('PAIRS',len(births),'NEW BIRTHS',plan['unique_newer_births'],'DRIFT EPISODES',len(drifts),'CRITICAL FRAMES',sum(map(len,frames.values())))
if __name__=='__main__':main()
