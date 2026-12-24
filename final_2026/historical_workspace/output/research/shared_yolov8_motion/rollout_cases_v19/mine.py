"""Collect actual causal tracking states; apply GT labels only after scene replay."""
from pathlib import Path
import sys,json,copy,types,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'association_training_v18'))
import assoc_config as q
import infer_res as io
from id_tracker import Tracker
import contexts,runtime
import numpy as np,torch
OUT=HERE/'results'
STAGE_CODE=next(c for c in Tracker.update.__code__.co_consts if isinstance(c,types.CodeType) and c.co_name=='stage')
SCENES=['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']

def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [serial(x) for x in v]
    return v

def traced_update(tracker,boxes,centres,before):
    """Observe original stage inputs/decisions without replacing tracker code."""
    stages=[];active={}
    def trace(frame,event,arg):
        if frame.f_code is not STAGE_CODE:return
        loc=frame.f_locals
        if event=='call':
            pool=loc['pool'];indices=list(loc['indices'])
            rows=[dict(track_id=t.id,descriptor=copy.deepcopy(before[t.id]),prediction=loc['predictions'][t.id].copy()) for t in pool if t.id in before]
            item=dict(stage=loc['stage_name'],minimum=loc['minimum'],indices=indices,rows=rows,pairs=[])
            stages.append(item);active[id(frame)]=item
        elif event=='return':
            item=active.pop(id(frame));item['pairs']=[(int(loc['pool'][i].id),int(loc['indices'][j])) for i,j in loc.get('pairs',[])]
    old=sys.getprofile();sys.setprofile(trace)
    try:outputs=tracker.update(boxes,np.zeros((len(boxes),64),np.float32),centres)
    finally:sys.setprofile(old)
    return outputs,stages

def owners(boxes,rows):
    """Person owner only if unique; conservative background/ignore categories."""
    from assignment import iou_matrix
    boxes=np.asarray(boxes,float).reshape(-1,4)
    if len(rows)==0:return [dict(kind='background',owner=None) for _ in boxes]
    gb=rows[:,2:6].copy();gb[:,2:]+=gb[:,:2]
    ov=iou_matrix(boxes,gb);valid=(rows[:,6]!=0)&(rows[:,7]==1)&(rows[:,4]>0)&(rows[:,5]>0)
    out=[]
    for a in ov:
        hits=np.flatnonzero((a>=.5)&valid)
        if len(hits)==1 and not ((a>=.5)&~valid).any():out.append(dict(kind='person',owner=int(rows[hits[0],1])))
        elif a.max(initial=0)<.1:out.append(dict(kind='background',owner=None))
        else:out.append(dict(kind='unknown',owner=None))
    return out

def label_scene(scene,snapshots,gts):
    byframe={int(f):gts[gts[:,0]==f] for f in np.unique(gts[:,0])};empty=np.empty((0,gts.shape[1]));cases=[];anchors={};audit=[]
    def own(box,f):return owners([box],byframe.get(f,empty))[0]
    for snap in snapshots:
        frame=snap['frame'];boxes=np.asarray(snap['boxes'],float).reshape(-1,5);labels=owners(boxes[:,:4],byframe.get(frame,empty))
        for stage in snap['stages']:
            indices=stage['indices'];chosen=dict(stage['pairs']);candidate_labels=[labels[j] for j in indices]
            for row in stage['rows']:
                tid=row['track_id'];d=row['descriptor'];history=d.pop('label_history');past=[own(h['box'],h['frame']) for h in history]
                root=anchors.get(tid)
                if root is None:
                    for a,b in zip(past,past[1:]):
                        if a['kind']=='person' and b['kind']=='person' and a['owner']==b['owner']:root=a['owner'];anchors[tid]=root;break
                source=past[-1];consistent=len(past)>=2 and source['kind']=='person' and past[-2]['kind']=='person' and source['owner']==past[-2]['owner']
                gid=source['owner'] if consistent else None
                contaminated=gid is not None and root is not None and gid!=root
                if gid is None or contaminated:
                    audit.append(dict(scene=scene,frame=frame,track_id=tid,stage=stage['stage'],reason='root_identity_changed' if contaminated else 'uncertain_last_two_observations'));continue
                positive=[j for j in indices if labels[j]['kind']=='person' and labels[j]['owner']==gid]
                k=chosen.get(tid);selected=labels[k] if k is not None else None
                if k is None:outcome='missed_positive' if positive else 'unmatched_no_positive'
                elif selected['kind']=='unknown':outcome='selected_unknown'
                elif selected['kind']=='background':outcome='matched_background'
                elif selected['owner']!=gid:outcome='matched_wrong_person'
                else:outcome='matched_correct_person'
                # Unknown candidates remain in the audit; never silently label them as negative.
                unknown=any(x['kind']=='unknown' for x in candidate_labels)
                target_kind='candidate' if positive and not unknown else ('no_match' if not positive and not unknown else 'audit_only_unknown')
                cb=boxes[indices,:4].copy();tr=snap['transform']
                if len(cb):cb[:,[0,2]]=(cb[:,[0,2]]*tr['sx']+tr['left'])/320;cb[:,[1,3]]=(cb[:,[1,3]]*tr['sy']+tr['top'])/320
                current=byframe.get(frame,empty);current=current[(current[:,1]==gid)&(current[:,6]!=0)&(current[:,7]==1)]
                target=None
                if len(current)==1:
                    centre=current[0,2:4]+current[0,4:6]/2;wh=np.asarray(d['source_box'])[2:]-np.asarray(d['source_box'])[:2];target=((centre-np.asarray(d['kf_center']))/wh).tolist()
                positive_any=any(x['kind']=='person' and x['owner']==gid for x in labels)
                cases.append(dict(scene=scene,frame=frame,track_id=tid,source_GT=gid,root_GT=root,stage=stage['stage'],elapsed=d['elapsed'],source_frame=d['source_frame'],outcome=outcome,target_kind=target_kind,
                    selected_det_index=k,selected_GT=None if selected is None else selected['owner'],positive_indices=positive,candidate_indices=indices,candidate_labels=candidate_labels,candidate_boxes=cb.tolist(),minimum_IoU=stage['minimum'],
                    current_person_GT_present=len(current)==1,positive_in_all_detections=positive_any,positive_in_stage=bool(positive),motion_target=target,descriptor=d,prediction=row['prediction'],unknown_candidates_present=unknown,
                    actionable_no_match=target_kind=='no_match' and len(indices)>0))
    return cases,audit

def main(limit=None):
    OUT.mkdir(parents=True,exist_ok=True);seed=q.SEEDS[0];arm='A_effective';checkpoint=q.path(arm,seed);split=json.loads(q.source.BASE.SPLIT.read_text())
    plan=dict(stage='actual rollout failure/no-match collection only; no new training or performance claim',source_arm=arm,seed=seed,selection='V18 frozen validation recommendation; fixed first seed, never best evaluation seed',checkpoint=str(checkpoint),checkpoint_sha256=q.digest(checkpoint),alpha=.25,size=640,
        train_scenes=SCENES,training_period='Frames1 through floor(N/2), before split first_original_frame; real elapsed states, no simulated missed observations',validation_scenes=list(q.source.reference.split('validation')),evaluation_scenes=list(q.source.reference.split('evaluation')),
        label_rules='GT only after scene rollout; unique valid IoU>=.5 owner; background if max allGT IoU<.1; rest unknown. Last2 observations same person and consistent first stable track anchor; exclude contaminated source states.',
        candidate_rules='Exact original stage pool including empty pools; no GT candidate pruning. Keep unknown candidates as audit only. candidate target or explicit no_match only when every candidate label known. No-match is stage-local absence of correct eligible detection, not physical person absence.',
        limitations='Training scenes already used previously; first seed only; sampled root identity labels conservative, not official IDSW. Positive ownership may remain ambiguous; geometry-only head does not learn abstention. No training/validation results added in this collection step.',debug_limit=limit)
    target=OUT/'plan.json'
    if target.exists():assert json.loads(target.read_text())==plan
    else:q.save(target,plan)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);io.cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    model,_=q.source.load(checkpoint);model.eval().requires_grad_(False);summaries=[];allchecks=[]
    for scene in SCENES:
        marker=OUT/scene/'complete.json'
        if marker.exists():summaries.append(json.loads(marker.read_text()));continue
        info=split[scene];n=min(info['first_original_frame']-1,info['original_frames']//2)
        if limit:n=min(n,limit)
        tracker=Tracker(info['fps'],0,None);histories={};maps={};snapshots=[];replay=[];exports=[]
        for frame in range(1,n+1):
            image,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{frame:06d}.jpg',640);transform=io.virtual320(tr,640)
            with torch.no_grad():
                raw=model.detector(image);p3=model.features[0].detach().clone();pred=raw[0] if isinstance(raw,(list,tuple)) else raw;boxes=io.decode(pred,tr,.1)
                centres,_=runtime.correction_centers(model,tracker,histories,maps,p3,transform,info['fps'],.25)
            before={}
            for t in contexts.eligible(tracker,histories,frame,maps):
                d=contexts.describe(t,histories,frame,info['fps'],transform);d['label_history']=copy.deepcopy(histories[t.id][-2:]);before[t.id]=d
            out,stages=traced_update(tracker,boxes,centres,before);contexts.observe(tracker,boxes,histories)
            snapshots.append(dict(frame=frame,boxes=boxes.copy(),transform=transform,stages=stages));replay.append((boxes.copy(),copy.deepcopy(centres)));exports.extend(out)
            maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
            if frame%100==0:print(scene,frame,'GT-free frames replayed',flush=True)
        # Prove profiler did not alter any tracker decisions, using identical detections/centres.
        plain=Tracker(info['fps'],0,None);reference=[]
        for boxes,centres in replay:reference.extend(plain.update(boxes,np.zeros((len(boxes),64),np.float32),centres))
        aa=np.array(exports,float).reshape(-1,7);bb=np.array(reference,float).reshape(-1,7);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes()
        # First GT read in scene occurs only after both GT-free rollouts complete.
        gtpath=q.source.reference.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2)
        cases,audit=label_scene(scene,snapshots,gt);root=OUT/scene;root.mkdir(parents=True,exist_ok=True)
        with (root/'cases.jsonl').open('w') as f:
            for c in cases:f.write(json.dumps(serial(c))+'\n')
        q.write(root/'excluded_sources.csv',audit)
        from collections import Counter
        summary=dict(scene=scene,frames=n,source_frames_only_first_half=True,queries=len(cases),outcomes=dict(Counter(c['outcome'] for c in cases)),targets=dict(Counter(c['target_kind'] for c in cases)),actionable_no_match=sum(c['actionable_no_match'] for c in cases),excluded_source_queries=len(audit),gt_sha256=q.digest(gtpath),cases_sha256=q.digest(root/'cases.jsonl'),traced_vs_original_outputs_byte_exact=True)
        q.save(marker,summary);summaries.append(summary);print('COMPLETE',summary,flush=True)
    assert q.digest(checkpoint)==plan['checkpoint_sha256'];q.save(OUT/'summary.json',dict(scenes=summaries,training_only=True,new_models_trained=False,validation_untouched=True));print('ALL TRAIN SCENES MINED',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int);main(p.parse_args().limit)
