from pathlib import Path
import json,csv,collections,hashlib
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'postclip_sequence_v22/results';OUT.mkdir(parents=True,exist_ok=True);SEED=20261201

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=json.loads((OLD/'plan.json').read_text());timeline={};events=[];counts={}
    for phase in ['validation','evaluation']:
        rows=list(csv.DictReader((OLD/'arms/original/tracking'/phase/'CLEAR_matches.csv').open()))
        for r in rows:
            if not r['variant'].startswith(f's{SEED}_'):continue
            mode='OFF' if r['variant'].endswith('a000') else 'ON';key=(phase,r['sequence'],int(r['gt_id']),mode);timeline.setdefault(key,[]).append(dict(frame=int(r['frame']),track_id=int(r['track_id']),IDSW=r['IDSW']=='True',IoU=float(r['IoU'])))
        for mode,suffix in [('OFF','a000'),('ON','a025')]:
            actual=sum(r['IDSW']=='True' for r in rows if r['variant']==f's{SEED}_r640_{suffix}');ref=next(r for r in csv.DictReader((OLD/f'{phase}_tracking.csv').open()) if r['rule']=='original' and r['variant']==f's{SEED}_r640_{suffix}');assert actual==int(ref['IDSW']);counts[f'{phase}_{mode}']=actual
    for key,seq in timeline.items():
        seq.sort(key=lambda r:r['frame']);phase,scene,gid,mode=key
        for i,r in enumerate(seq):
            if not r['IDSW']:continue
            assert i>0 and seq[i-1]['track_id']!=r['track_id'];f=r['frame'];other='ON' if mode=='OFF' else 'OFF';opp=timeline.get((phase,scene,gid,other),[]);near=[x for x in opp if abs(x['frame']-f)<=10];local=[x for x in seq if abs(x['frame']-f)<=10];opp_switches=sum(x['IDSW'] for x in near);events.append(dict(phase=phase,scene=scene,GT_id=gid,mode=mode,frame=f,previous_match_frame=seq[i-1]['frame'],previous_track_id=seq[i-1]['track_id'],new_track_id=r['track_id'],gap=f-seq[i-1]['frame'],other_window_switches=opp_switches,other_window_matches=len(near),own_window_matches=len(local),other_switch_same_frame=any(x['IDSW'] and x['frame']==f for x in opp)))
    events.sort(key=lambda r:(r['phase']!='validation',r['scene'],r['frame'],r['GT_id'],r['mode']));selected=[];used=set()
    def take(label,predicate):
        candidates=[r for r in events if predicate(r) and (r['phase'],r['scene'],r['GT_id']) not in used]
        if not candidates:return False
        r=dict(candidates[0]);r['case']=f'C{len(selected)+1}';r['category']=label;on=timeline[(r['phase'],r['scene'],r['GT_id'],'ON')];prev=[x for x in on if x['frame']<r['frame']];r['intervention_track_id']=prev[-1]['track_id'] if prev else None;r['clip_start']=max(1,min(r['frame']-12,r['previous_match_frame']-2));r['clip_end']=r['frame']+16;selected.append(r);used.add((r['phase'],r['scene'],r['GT_id']));return True
    # Descriptive category-balanced examples, not a new model/seed selection.
    take('OFF switch, ON locally avoids switch',lambda r:r['mode']=='OFF' and r['other_window_switches']==0 and r['other_window_matches']>=15 and r['gap']<=8)
    take('ON switch, OFF locally avoids switch',lambda r:r['mode']=='ON' and r['other_window_switches']==0 and r['other_window_matches']>=15 and r['gap']<=8)
    take('Both modes switch at this frame',lambda r:r['mode']=='ON' and r['other_switch_same_frame'] and r['gap']<=8)
    take('Evaluation actual ON switch',lambda r:r['phase']=='evaluation' and r['mode']=='ON' and r['gap']<=8)
    take('Switch after a missing-match interval',lambda r:r['gap']>=2 and r['gap']<=20)
    for label in ['Additional ON switch','Additional OFF switch','Additional actual switch']:
        if len(selected)>=5:break
        take(label,lambda r:r['mode']==('ON' if 'ON' in label else 'OFF') and r['gap']<=15)
    assert len(selected)==5
    layout=json.loads((OLD/'layout.json').read_text())
    for r in selected:
        info=layout['splits'][r['phase']][r['scene']];r['clip_end']=min(r['clip_end'],info['validation_frames']);r['original_event_frame']=info['first_original_frame']+r['frame']-1
        if r['frame']-r['clip_start']>75:r['clip_start']=r['frame']-20
    checkpoint=source['checkpoints'][str(SEED)];plan=dict(task='Professor final scope:document existing trained residual MotionMLP and audit5 actual CLEAR IDSW cases;no new models or test tuning',seed=SEED,checkpoint=checkpoint,alpha=.25,case_selection='Fixed first seed, chronological earliest category-balanced actual evaluator switch events;local avoidance not overall success. Other-mode ±10frame match coverage filter;not best-seed or best-result selection.',counts_verified=counts,source_files={f'{p}_{name}':digest(OLD/name) if False else digest(OLD/'arms/original/tracking'/p/name) for p in ['validation','evaluation'] for name in ['CLEAR_matches.csv','metrics.csv']},cases=selected,intervention='At event frame only,remove correction for previous ON tracker ID;otherwise ON policy. Clone original ON pre-state/history,then recompute changed motion for remainder. Diagnostic;not deployable rule.',layout=layout,limitations='Actual CLEAR events,not V19/V20 owner transitions. ±10frame local switch differences are descriptive;whole-window/GT counts reported. Dataset development windows previously examined. KF+residual is not an independent neural-only model or literal5-centre MLP.')
    target=OUT/'plan.json'
    if target.exists():assert json.loads(target.read_text())==plan
    else:target.write_text(json.dumps(plan,indent=2))
    (OUT/'layout.json').write_text(json.dumps(layout,indent=2));(OUT/'cases.json').write_text(json.dumps(selected,indent=2));print(json.dumps(selected,indent=2))
if __name__=='__main__':main()
