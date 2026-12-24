"""Numeric-only SciPy oracle and offline identity diagnostics. No torch import."""
from pathlib import Path
import sys,json,csv,collections,hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent.parent/'modular_bytetrack'))
from assignment import match_overlaps,iou_matrix
DATA=Path.home()/'Downloads/MOT17/train'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
    with p.open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def owner(box,rows):
    if not len(rows):return dict(kind='background',owner=None)
    boxes=rows[:,2:6].copy();boxes[:,2:]+=boxes[:,:2];a=iou_matrix([box],boxes)[0];valid=(rows[:,6]!=0)&(rows[:,7]==1)&(rows[:,4]>0)&(rows[:,5]>0);hits=np.flatnonzero((a>=.5)&valid)
    if len(hits)==1 and not ((a>=.5)&~valid).any():return dict(kind='person',owner=int(rows[hits[0],1]))
    return dict(kind='background' if a.max(initial=0)<.1 else 'unknown',owner=None)
def obj(a,pairs):return len(pairs),sum(float(a[i,j]) for i,j in pairs)
def oracle(a,minimum):
    nr,nc=a.shape
    if nr==0 or nc==0:return []
    costs=np.zeros((nr,nc+nr));costs[:,:nc]=np.where(a>=minimum,-(min(nr,nc)+1+a),0.)
    ii,jj=linear_sum_assignment(costs);return [(int(i),int(j)) for i,j in zip(ii,jj) if j<nc and a[i,j]>=minimum]
def force(a,minimum,i,j):
    rows=[k for k in range(a.shape[0]) if k!=i];cols=[k for k in range(a.shape[1]) if k!=j]
    pairs=match_overlaps(a[np.ix_(rows,cols)],minimum,'hungarian');return [(i,j)]+[(rows[x],cols[y]) for x,y in pairs]
def label_track(meta,history,gts):
    past=meta['history'];labs=[owner(x['box'],gts.get(x['frame'],np.empty((0,9)))) for x in past]
    stable=len(labs)>=2 and labs[-1]['kind']=='person' and labs[-2]['kind']=='person' and labs[-1]['owner']==labs[-2]['owner']
    last=labs[-1]['owner'] if stable else None;anchor=None
    for a,b in zip(history,history[1:]):
        if b['frame']>meta['last_seen']:break
        aa=owner(a['box'],gts.get(a['frame'],np.empty((0,9))));bb=owner(b['box'],gts.get(b['frame'],np.empty((0,9))))
        if aa['kind']=='person' and bb['kind']=='person' and aa['owner']==bb['owner']:anchor=aa['owner'];break
    return dict(last_two_GT=last,anchor_GT=anchor,stable=stable,clean=stable and anchor==last,elapsed=None)
def category(label,source):
    if label['clean']:return 'same_person_duplicate' if label['last_two_GT']==source else 'different_person'
    if label['stable'] and label['anchor_GT'] is not None and label['anchor_GT']!=label['last_two_GT']:return 'identity_drift'
    return 'uncertain_source'
def check_small():
    import itertools
    count=0
    for nr in range(1,4):
        for nc in range(1,4):
            rng=np.random.default_rng(nr*10+nc)
            for _ in range(8):
                a=rng.uniform(0,1,(nr,nc));minimum=.3
                for i,j in zip(*np.nonzero(a>=minimum)):
                    p=force(a,minimum,int(i),int(j));options=[]
                    for choices in itertools.product(range(-1,nc),repeat=nr):
                        if choices[i]!=j:continue
                        real=[x for x in choices if x>=0]
                        if len(real)!=len(set(real)):continue
                        if any(col>=0 and a[row,col]<minimum for row,col in enumerate(choices)):continue
                        pp=[(row,col) for row,col in enumerate(choices) if col>=0];options.append(obj(a,pp))
                    expected=max(options);actual=obj(a,p);assert actual[0]==expected[0] and abs(actual[1]-expected[1])<1e-9;count+=1
    return count

def main():
    plan=json.loads((OUT/'plan.json').read_text());checks=json.loads((OUT/'collection_checks.json').read_text());targets=json.loads((OUT/'targets.json').read_text());queries=[];rivals=[];problem_checks=[];stage_oracles={}
    for scene in plan['scenes']:
        root=OUT/scene;marker=json.loads((root/'complete.json').read_text());assert digest(root/'stages.json')==marker['stages_sha256'] and digest(root/'history.json')==marker['history_sha256'];assert digest(DATA/scene/'gt/gt.txt')==marker['gt_sha256']
        gt=np.loadtxt(DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};history=json.loads((root/'history.json').read_text());exports=np.loadtxt(root/'outputs.csv',delimiter=',',ndmin=2);output_lookup={(int(r[0]),int(r[1])):r[2:6] for r in exports}
        stages={(snap['frame'],s['stage']):(snap,s) for snap in json.loads((root/'stages.json').read_text()) for s in snap['stages']}
        for (frame,stage),(snap,s) in stages.items():
            a=np.asarray(s['overlap'],float);p=match_overlaps(a,s['minimum'],'hungarian');assert p==[tuple(x) for x in s['pairs']];ind=oracle(a,s['minimum']);x,y=obj(a,p),obj(a,ind);assert x[0]==y[0] and abs(x[1]-y[1])<1e-8
            rebuilt=iou_matrix(s['predictions'],np.asarray(snap['boxes'])[s['indices'],:4]);assert a.shape==rebuilt.shape and np.array_equal(a,rebuilt)
            stage_oracles[(scene,frame,stage)]=dict(pairs=p,greedy=match_overlaps(a,s['minimum'],'greedy'))
            problem_checks.append(dict(scene=scene,frame=frame,stage=stage,rows=a.shape[0],columns=a.shape[1],matches=x[0],sum_IoU=x[1],independent_matches=y[0],independent_sum_IoU=y[1]))
        for c in [c for c in targets if c['scene']==scene]:
            frame=c['frame'];snap,s=stages[(frame,c['stage'])];a=np.asarray(s['overlap'],float);minimum=s['minimum'];i=s['track_ids'].index(c['track_id']);p=stage_oracles[(scene,frame,c['stage'])]['pairs'];bycol={j:r for r,j in p};chosen=dict(p);assert i not in chosen
            boxlabels=[owner(b[:4],gts[frame]) for b in snap['boxes']];positive=[j for j,det in enumerate(s['indices']) if boxlabels[det]['kind']=='person' and boxlabels[det]['owner']==c['source_GT'] and a[i,j]>=minimum];assert positive
            this_rivals=[]
            for j in positive:
                assert j in bycol,'Unmatched row and free eligible column would violate max cardinality'
                winner=bycol[j];meta=s['rows'][winner];label=label_track(meta,history.get(str(meta['track_id']),[]),gts);kind=category(label,c['source_GT'])
                rr=dict(scene=scene,frame=frame,stage=c['stage'],query_track=c['track_id'],source_GT=c['source_GT'],candidate_det=s['indices'][j],winner_track=meta['track_id'],winner_category=kind,winner_last_two_GT=label['last_two_GT'],winner_anchor_GT=label['anchor_GT'],query_elapsed=c['elapsed'],winner_elapsed=frame-meta['last_seen'],query_IoU=float(a[i,j]),winner_IoU=float(a[winner,j]),query_minus_winner_IoU=float(a[i,j]-a[winner,j]))
                rivals.append(rr);this_rivals.append(rr)
            kinds=set(r['winner_category'] for r in this_rivals);group=next(iter(kinds)) if len(kinds)==1 else 'mixed_competitors'
            greedy=dict(stage_oracles[(scene,frame,c['stage'])]['greedy']);gj=greedy.get(i);greedy_result='unmatched' if gj is None else ('correct_person' if s['indices'][gj] in c['positive_indices'] else 'other_candidate')
            direct={bycol[j] for j in positive};keep=[r for r in range(a.shape[0]) if r not in direct];removed=match_overlaps(a[keep],minimum,'hungarian');reassigned={keep[r]:j for r,j in removed};rj=reassigned.get(i);removal='unmatched' if rj is None else ('correct_person' if s['indices'][rj] in c['positive_indices'] else 'other_candidate')
            forced=[force(a,minimum,i,j) for j in positive];best=max(forced,key=lambda pp:obj(a,pp));oldobj=obj(a,p);newobj=obj(a,best);cardloss=oldobj[0]-newobj[0];iouloss=oldobj[1]-newobj[1];assert cardloss>=0 and (cardloss>0 or iouloss>=-1e-8)
            if cardloss:objective_reason='target_match_costs_cardinality'
            elif abs(iouloss)<1e-8:objective_reason='equal_objective_tie'
            else:objective_reason='target_match_costs_summed_IoU'
            finalbox=output_lookup.get((frame,c['track_id']));final='no_output' if finalbox is None else ('correct_person' if owner(finalbox,gts[frame])==dict(kind='person',owner=c['source_GT']) else 'other_or_unknown_output')
            # Number of other rows whose stage decision changes under the best forced-target oracle.
            forcedmap=dict(best);affected=sum(chosen.get(r)!=forcedmap.get(r) for r in range(a.shape[0]) if r!=i)
            queries.append(dict(scene=scene,frame=frame,stage=c['stage'],track_id=c['track_id'],source_GT=c['source_GT'],elapsed=c['elapsed'],rival_category=group,rivals=len(direct),positive_candidates=len(positive),any_query_IoU_exceeds_winner=any(r['query_minus_winner_IoU']>1e-9 for r in this_rivals),greedy_result=greedy_result,remove_direct_rivals_result=removal,forced_target_reason=objective_reason,forced_cardinality_loss=cardloss,forced_sum_IoU_loss=iouloss,other_rows_changed=affected,final_same_frame_output=final))
    assert len(queries)==306;small=check_small();write(OUT/'queries.csv',queries);write(OUT/'rivals.csv',rivals);write(OUT/'assignment_oracle_checks.csv',problem_checks)
    count=lambda k:dict(collections.Counter(r[k] for r in queries))
    summary=dict(queries=len(queries),unique_track_frame=len({(r['scene'],r['frame'],r['track_id']) for r in queries}),stages=len(problem_checks),rival_edges=len(rivals),rival_categories=count('rival_category'),rival_edge_categories=dict(collections.Counter(r['winner_category'] for r in rivals)),forced_target_reason=count('forced_target_reason'),final_same_frame_output=count('final_same_frame_output'),greedy=count('greedy_result'),remove_direct_rivals=count('remove_direct_rivals_result'),query_has_higher_IoU_than_winner=sum(r['any_query_IoU_exceeds_winner'] for r in queries),small_exhaustive_cases=small,training_only=True,new_model_trained=False,validation_improvement_tested=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'verification.json').write_text(json.dumps(dict(all306_replayed=True,all_full_stage_original_matrices_rebuilt_exact=True,all_full_stage_own_vs_SciPy_objectives_equal=True,forced_target_checked_against_small_exhaustive=small,all_eligible_positive_columns_assigned_to_competitors=True,checkpoint_unchanged=digest(Path(plan['source_checkpoint']))==plan['checkpoint_sha256'],GT_only_offline=True,training_only=True),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
