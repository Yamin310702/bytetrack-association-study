"""GT-free replay of V19; retain full competing rows only at frozen target stages."""
from pathlib import Path
import sys,json,types,copy,csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rollout_cases_v19'))
import mine as previous
q=previous.q;io=previous.io;Tracker=previous.Tracker;contexts=previous.contexts;runtime=previous.runtime
import numpy as np,torch
OUT=HERE/'results';OLD=previous.OUT
STAGE_CODE=previous.STAGE_CODE

def collect_stage(tracker,boxes,centres,metadata,wanted):
    stages=[];active={}
    def trace(frame,event,arg):
        if frame.f_code is not STAGE_CODE:return
        loc=frame.f_locals
        if event=='call':
            if loc['stage_name'] not in wanted:return
            ids=[t.id for t in loc['pool']]
            s=dict(stage=loc['stage_name'],minimum=loc['minimum'],indices=list(loc['indices']),track_ids=ids,
                rows=[copy.deepcopy(metadata[tid]) for tid in ids],predictions=[loc['predictions'][tid].copy() for tid in ids])
            stages.append(s);active[id(frame)]=s
        elif event=='return' and id(frame) in active:
            s=active.pop(id(frame));s['pairs']=[list(p) for p in loc.get('pairs',[])];s['overlap']=loc.get('overlap',np.empty((len(s['track_ids']),len(s['indices'])))).copy()
    old=sys.getprofile();sys.setprofile(trace)
    try:out=tracker.update(boxes,np.zeros((len(boxes),64),np.float32),centres)
    finally:sys.setprofile(old)
    return out,stages

def main():
    OUT.mkdir(parents=True,exist_ok=True);oldplan=json.loads((OLD/'plan.json').read_text());targets=[]
    for scene in oldplan['train_scenes']:
        for line in (OLD/scene/'cases.jsonl').open():
            c=json.loads(line)
            if c['missed_positive_reason']=='global_assignment_competition':targets.append(c)
    assert len(targets)==306
    plan=dict(task='Full stage rivalry/assignment diagnostic for all306 V19 competition queries; no new training or runtime rule change',target_count=len(targets),source_checkpoint=oldplan['checkpoint'],checkpoint_sha256=oldplan['checkpoint_sha256'],seed=oldplan['seed'],alpha=.25,size=640,
        scenes=oldplan['train_scenes'],source_case_hashes={s:q.digest(OLD/s/'cases.jsonl') for s in oldplan['train_scenes']},source_miner_sha256=q.digest(Path(previous.__file__)),
        labels='GT offline after original scene replay; competitor last-two owners plus first stable anchor known by source frame. Unknown and contaminated competitors reported separately.',
        tests=['V19 target stage decisions exactly reproduced','Full stage own Hungarian objective checked independently with SciPy','Force target to positive:constrained objective loss','Remove direct winning rivals:local reassignment only','Greedy control:stage-local labels only'],
        scope='Training scenes first halves only, fixed first seed; counts are stage-query events, not IDSW/FN. GT-constrained/remove-rival trials are diagnostic oracles, not deployable improvements. No validation/evaluation mining.')
    p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:q.save(p,plan)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);io.cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    model,_=q.source.load(Path(plan['source_checkpoint']));model.eval().requires_grad_(False);all_summaries=[]
    q.save(OUT/'targets.json',previous.serial(targets))
    split=json.loads(q.source.BASE.SPLIT.read_text())
    for scene in plan['scenes']:
        root=OUT/scene;root.mkdir(parents=True,exist_ok=True);marker=root/'complete.json'
        if marker.exists():all_summaries.append(json.loads(marker.read_text()));continue
        relevant=[c for c in targets if c['scene']==scene];wanted={}
        for c in relevant:wanted.setdefault(c['frame'],set()).add(c['stage'])
        n=json.loads((OLD/scene/'complete.json').read_text())['frames'];tracker=Tracker(split[scene]['fps'],0,None);history={};maps={};snapshots=[];replays=[];exports=[];chunks=[];offsets=[0]
        for frame in range(1,n+1):
            image,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{frame:06d}.jpg',640)
            with torch.no_grad():
                raw=model.detector(image);p3=model.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1)
                centres,_=runtime.correction_centers(model,tracker,history,maps,p3,io.virtual320(tr,640),split[scene]['fps'],.25)
            metadata={t.id:dict(track_id=t.id,confirmed=t.confirmed,state=t.state,last_seen=t.last_seen,history=copy.deepcopy(history.get(t.id,[])[-2:]),source_box=t.box.copy()) for t in tracker.tracks}
            if frame in wanted:out,stages=collect_stage(tracker,boxes,centres,metadata,wanted[frame]);snapshots.append(dict(frame=frame,boxes=boxes.copy(),stages=stages))
            else:out=tracker.update(boxes,np.zeros((len(boxes),64),np.float32),centres)
            contexts.observe(tracker,boxes,history);exports.extend(out);replays.append((boxes.copy(),copy.deepcopy(centres)));chunks.append(boxes.copy());offsets.append(offsets[-1]+len(boxes))
            maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
            if frame%150==0:print(scene,frame,'GT-free replay',flush=True)
        plain=Tracker(split[scene]['fps'],0,None);again=[]
        for boxes,centres in replays:again.extend(plain.update(boxes,np.zeros((len(boxes),64),np.float32),centres))
        aa=np.array(exports,float).reshape(-1,7);bb=np.array(again,float).reshape(-1,7);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes()
        lookup={(s['frame'],stage['stage']):stage for s in snapshots for stage in s['stages']}
        for c in relevant:
            s=lookup[(c['frame'],c['stage'])];i=s['track_ids'].index(c['track_id']);assert not any(a==i for a,b in s['pairs']);ov=s['overlap'][i];allowed=[s['indices'][j] for j in np.flatnonzero(ov>=s['minimum'])];assert allowed==c['eligible_candidate_indices']
        # Only now load GT, strictly after all causal replay decisions.
        gtpath=q.source.reference.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2)
        q.save(root/'stages.json',previous.serial(snapshots));q.save(root/'history.json',previous.serial(history));q.save(root/'centres.json',previous.serial([v for b,v in replays]));np.savez_compressed(root/'detections.npz',boxes=np.concatenate(chunks),offsets=np.array(offsets))
        with (root/'outputs.csv').open('w',newline='') as f:csv.writer(f).writerows(exports)
        summary=dict(scene=scene,frames=n,target_queries=len(relevant),target_stages=sum(len(s['stages']) for s in snapshots),stages_sha256=q.digest(root/'stages.json'),history_sha256=q.digest(root/'history.json'),gt_sha256=q.digest(gtpath),original_replay_byte_exact=True,V19_all_target_decisions_reproduced=True)
        q.save(marker,summary);all_summaries.append(summary);print('COMPLETE',summary,flush=True)
    assert q.digest(Path(plan['source_checkpoint']))==plan['checkpoint_sha256'];q.save(OUT/'collection_checks.json',dict(scenes=all_summaries,training_only=True,no_GT_in_replay=True,no_model_update=True));print('ALL306 TARGETS REPLAYED',flush=True)
if __name__=='__main__':main()
