"""Nonmutating epoch4 replay plus past-only lost-ID rejection audit."""
from pathlib import Path
import sys,json,csv,gzip,collections
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'epoch4_fn_audit_v61'))
import common as c
import torch,numpy as np
from network import load,scorer
from assignment import iou_matrix
from trace_tracker import Tracker
from trace_support import snapshot
from classify import route
from logic import prior_sources,evidence,source_status,gap_bucket

def main():
    p=c.prepare();OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(task='Epoch4 FN + past-native-ID rejection audit',date='2026-12-13',parent_plan_sha256=c.sha(c.OUT/'plan.json'),
        inputs=p['inputs'],rank_models=p['rank_models'],
        source_trace_sha256=c.sha(c.HERE/'trace_tracker.py'),source_tracker_sha256=p['source_tracker_sha256'],
        code={f:c.sha(HERE/f) for f in ['audit.py','logic.py','test_logic.py']},
        source_rule='Past-only native CLEAR GT-to-track matches. Keep all historical IDs; primary ID = most recent correct match, lower track-ID tie. Strict past last-two-box + gallery owner agreement reported separately. Latest match to other GT is conflict, not clean re-link evidence.',
        rejection_rule='For primary historical ID, keep all clean target detection routes; primary edge = furthest actual reached stage by existing V61 rank, then GT IoU/score/lower index. Not causal attribution or counterfactual recovery claim.',
        cohort='All8159E4FNs,focus1834conservativelycleanIoU>=.5supportedcases,3seeds09/13reuseddevelopment. No training,no policy changes,no future GT input.',
        gap='Missing observations = current frame - source last observation -1. Frames since native correct match is separate. GT absence/visibility reported descriptively,not proof physical occlusion.')
    pp=OUT/'plan.json'
    if pp.exists():assert json.loads(pp.read_text())==plan,'Plan changed'
    else:c.save(pp,plan)
    with gzip.open(c.OUT/'cases.jsonl.gz','rt') as h:old={(r['seed'],r['sequence'],r['frame'],r['gt_id']):r for r in map(json.loads,h)}
    with (c.V59/'results/tracking/validation_development_half/CLEAR_matches.csv').open() as h:matches=[r for r in csv.DictReader(h) if r['variant'].startswith('e04_s')]
    bymatch=collections.defaultdict(list)
    for r in matches:bymatch[(int(r['variant'].split('_s')[1]),r['sequence'],int(r['frame']))].append(r)
    owner=c.module('v63_owner',ROOT/'recovery_failure_audit_v43/labels.py').owner
    original=c.module('v63_original',ROOT/'selective_gap_gate_v48/tracker.py').Tracker
    torch.set_num_threads(1);rows=[];checks=[];allrecords=[]
    with gzip.open(OUT/'FN_lost_ID_cases.jsonl.gz','wt') as dest:
      for entry in p['inputs']:
        seed=entry['seed'];scene=entry['sequence'];info=entry['info'];m,_=load(next(r['path'] for r in p['rank_models'] if r['seed']==seed));before={k:v.clone() for k,v in m.state_dict().items()};fn=scorer(m)
        t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');plain=original(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline')
        with np.load(entry['cache']) as zz:z={k:zz[k] for k in zz.files}
        with np.load(c.OUT/'native'/f's{seed}'/f'{scene}.npz') as zz:native={k:zz[k] for k in zz.files}
        assert str(native['bbox_format'])=='xyxy'
        gt=np.loadtxt(entry['GT'],delimiter=',',ndmin=2);gtby={f:gt[gt[:,0]==info['first_original_frame']+f-1] for f in range(1,info['validation_frames']+1)};owncache={}
        def own(f,b):
            key=(int(f),np.asarray(b,np.float64).tobytes())
            if key not in owncache:owncache[key]=owner(b,gtby[int(f)])
            return owncache[key]
        gh=collections.defaultdict(dict);latest={};stored={};removed={};exports=[];local=[]
        for f in range(1,info['validation_frames']+1):
            a,b=z['offsets'][f-1:f+1];d=z['boxes'][a:b];v=z['reid'][a:b];start=len(t.events)
            outputs=np.asarray(t.update(d,v),float);ref=np.asarray(plain.update(d,v),float);assert outputs.shape==ref.shape and outputs.tobytes()==ref.tobytes()
            exports.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in outputs]);events=t.events[start:]
            pre={s['id']:s for s in t.trace_before};stored.update(pre);after_ids={tt.id for tt in t.tracks}
            for tid in pre:
                if tid not in after_ids and tid not in removed:removed[tid]=f
            aa,bb=native['gt_offsets'][f-1:f+1];gids=native['gt_ids'][aa:bb];gboxes=native['gt_boxes'][aa:bb];miss=native['FN_mask'][aa:bb]
            owners=[own(f,box[:4]) for box in d];ov=iou_matrix(gboxes,d[:,:4])
            for i in np.flatnonzero(miss):
                gid=int(gids[i]);key=(seed,scene,f,gid);prior=old[key];sources=prior_sources(gid,gh,latest,f)
                r={k:prior[k] for k in ['seed','sequence','frame','original_frame','gt_id','GT_box','GT_visibility','coverage','category']};r['previous_audit_category']=r.pop('category');r['historical_ID_count']=len(sources);r['sources']=[];r['clean_detections']=[]
                clean=[k for k in np.flatnonzero(ov[i]>=.5) if owners[k]==gid]
                assert len(clean)==prior['clean_boxes']
                for k in clean:r['clean_detections'].append(dict(det_index=int(k),box=d[k,:4].tolist(),score=float(d[k,4]),GT_IoU=float(ov[i,k])))
                if not clean:r['rejection']='outside_clean_supported_cohort'
                else:
                    for ps in sources:
                        tid=ps['track_id'];assert tid in stored
                        s=stored[tid];gap=f-s['last_seen']-1
                        x=dict(ps,**evidence(gid,s,own),source_status=source_status(ps,s,t.trace_retained),last_observation_frame=s['last_seen'],missing_observations=gap,gap_bucket=gap_bucket(gap),source_state=s['state'],source_confirmed=s['confirmed'],source_box=s['box'].tolist(),removed_frame=removed.get(tid),routes=[])
                        if tid not in t.trace_retained:
                            x['rejection']='expired_or_removed';x['prediction']=None
                        else:
                            x['prediction']=t.trace_predictions[tid].tolist()
                            for det in r['clean_detections']:
                                k=det['det_index'];q=route(s,k,det['score'],f,t.trace_stages,events,t.trace_predictions);q.update(det)
                                selected=q.get('selected_det_index');q['selected_detection_owner']=owners[selected] if selected is not None else None
                                q['selected_detection_box']=d[selected,:4].tolist() if selected is not None else None
                                rival=q.get('selected_track_for_detection');q['rival_last_native_GT']=latest.get(rival,{}).get('gt_id');q['rival_last_native_match_frame']=latest.get(rival,{}).get('frame')
                                x['routes'].append(q)
                            best=max(x['routes'],key=lambda q:(q['rank'],q['GT_IoU'],q['score'],-q['det_index']));x['primary_route']=best;x['rejection']=best['category']
                        # Full annotation rows only classify missed-frame context, never control tracking.
                        prior_gt=[gtby[ff][(gtby[ff][:,1]==gid)&(gtby[ff][:,6]!=0)&(gtby[ff][:,7]==1)] for ff in range(ps['last_correct_match_frame']+1,f)]
                        x['intervening_GT_absent_frames']=sum(not len(g) for g in prior_gt)
                        x['intervening_GT_low_visibility_frames']=sum(bool(len(g)) and float(g[0,8])<.5 for g in prior_gt)
                        r['sources'].append(x)
                    if r['sources']:
                        chosen=r['sources'][0];r['primary_source']=chosen;r['rejection']=chosen['rejection'];r['primary_source_status']=chosen['source_status'];r['primary_evidence']=chosen['source_evidence'];r['missing_observations']=chosen['missing_observations'];r['gap_bucket']=chosen['gap_bucket']
                    else:r.update(rejection='no_previous_native_matched_ID',primary_source_status='no_previous_ID',primary_evidence='not_applicable',gap_bucket='no_prior_match',missing_observations=None)
                flat={k:r.get(k) for k in ['seed','sequence','frame','original_frame','gt_id','GT_visibility','coverage','previous_audit_category','historical_ID_count','rejection','primary_source_status','primary_evidence','missing_observations','gap_bucket']}
                ps=r.get('primary_source',{});flat.update(source_track=ps.get('track_id'),last_correct_match_frame=ps.get('last_correct_match_frame'),last_native_GT=ps.get('last_native_GT'),last_observation_frame=ps.get('last_observation_frame'),all_source_rejections='|'.join(sorted({x['rejection'] for x in r['sources']})))
                rows.append(flat);local.append(r);allrecords.append(r);dest.write(json.dumps(r)+'\n')
            # Update identity history ONLY AFTER auditing current-frame FN.
            for mm in bymatch[(seed,scene,f)]:
                tid=int(mm['track_id']);gid=int(mm['gt_id']);gh[gid][tid]=f;latest[tid]=dict(gt_id=gid,frame=f)
            for tt in t.tracks:stored[tt.id]=snapshot(tt,t.gallery)
        archived=np.loadtxt(entry['reference_prediction'],delimiter=',',ndmin=2);actual=np.asarray(exports,float);assert actual.shape==archived.shape and actual.tobytes()==archived.tobytes();assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
        cc=dict(seed=seed,sequence=scene,frames=info['validation_frames'],FN=len(local),clean_supported=sum(r['coverage']=='clean_useful_detection_present' for r in local),original_byte_exact=True,archived_byte_exact=True,weights_unchanged=True,past_only_native_ID_history=True)
        checks.append(cc);print(json.dumps(cc),flush=True)
    assert len(rows)==8159;c.write(OUT/'FN_lost_ID_cases.csv',rows);c.save(OUT/'replay_checks.json',checks)
    supported=[r for r in allrecords if r['coverage']=='clean_useful_detection_present'];assert len(supported)==1834
    def count(rr,k):return dict(collections.Counter(r.get(k,'not_applicable') for r in rr))
    subsets={}
    for name,rr in [('all_clean',supported),('has_previous_ID',[r for r in supported if r['sources']]),('strict_primary_source',[r for r in supported if r.get('primary_evidence')=='strict_same_person']),('retained_lost_primary',[r for r in supported if r.get('primary_source_status')=='retained_lost'])]:
        subsets[name]=dict(cases=len(rr),rejections=count(rr,'rejection'),source_status=count(rr,'primary_source_status'),evidence=count(rr,'primary_evidence'),gaps=count(rr,'gap_bucket'))
    summary=dict(total_FN=len(rows),coverage=count(allrecords,'coverage'),subsets=subsets,
        per_seed=[dict(seed=s,cases=sum(r['seed']==s for r in supported),rejections=count([r for r in supported if r['seed']==s],'rejection'),source_status=count([r for r in supported if r['seed']==s],'primary_source_status')) for s in p['seeds']],
        per_scene=[dict(sequence=sc,cases=sum(r['sequence']==sc for r in supported),rejections=count([r for r in supported if r['sequence']==sc],'rejection')) for sc in sorted({r['sequence'] for r in supported})],
        gap_rejections=[dict(gap=g,**count([r for r in supported if r.get('gap_bucket')==g],'rejection')) for g in ['0','1','2–4','5–15','16–30','31+','no_prior_match']],
        limitation='8159 person-frame FNs across three repeated-seed runs,not unique people. Descriptive routing,not recoverable-FN bound. Past CLEAR match is weaker identity evidence than strict history/gallery. Retained-lost status is pre-current-update; even stricter source proof doesnot guarantee counterfactual safe relink. No training or performance improvement claimed; development reused.')
    c.save(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
