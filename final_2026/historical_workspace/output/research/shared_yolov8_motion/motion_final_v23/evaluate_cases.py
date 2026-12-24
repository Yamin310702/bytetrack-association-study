from pathlib import Path
import sys,json,csv
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'postclip_sequence_v22/results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n

def main():
    plan=json.loads((OUT/'plan.json').read_text());n.OUT=OUT;n.LAYOUT=json.loads((OUT/'layout.json').read_text());rows=[];matches={};case_rows=[]
    for phase in ['validation','evaluation']:
        check=json.loads((OUT/'tracking'/phase/'replay_checks.json').read_text());assert check['all_baselines_exact'] and check['checkpoint_unchanged'];cls,metrics=n.modules();rr,mm=n.evaluate_tracking(phase,check['methods'],cls,metrics);rows.extend(dict(phase=phase,**r) for r in rr);matches[phase]=mm
        source=list(csv.DictReader((OLD/f'{phase}_tracking.csv').open()))
        for r in rr:
            if not r['variant'].endswith(('a000','a025')):continue
            archived=next(x for x in source if x['rule']=='original' and x['variant']==r['variant'])
            for k in ['IDSW','FP','FN','Frag','IDTP','IDFP','IDFN']:assert r[k]==int(archived[k])
            for k in ['HOTA','IDF1']:assert abs(r[k]-float(archived[k]))<1e-9
        ds=n.dataset(cls,OUT/'tracking'/phase/'MOT17/trackers',n.LAYOUT['splits'][phase],check['methods'])
        for c in [c for c in plan['cases'] if c['phase']==phase]:
            data=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(f's{plan["seed"]}_r640_a000',c['scene']),'pedestrian');validframes={f+1 for f,ids in enumerate(data['original_gt_ids']) if c['GT_id'] in ids};runtime=json.loads((OUT/'cases'/c['case']/'runtime.json').read_text());tid=c['intervention_track_id'];details=next((x for x in runtime['ON']['details'] if x['track_id']==tid),None)
            for label,variant in [('OFF',f's{plan["seed"]}_r640_a000'),('ON',f's{plan["seed"]}_r640_a025'),('DROP',f's{plan["seed"]}_r640_drop_{c["case"]}')]:
                seq=sorted([r for r in mm if r['variant']==variant and r['sequence']==c['scene'] and r['gt_id']==c['GT_id']],key=lambda r:r['frame']);at=next((r for r in seq if r['frame']==c['frame']),None);prev=[r for r in seq if r['frame']<c['frame']];window=[r for r in seq if c['clip_start']<=r['frame']<=c['clip_end']];windowGT=sum(c['clip_start']<=f<=c['clip_end'] for f in validframes);globalrow=next(r for r in rr if r['variant']==variant)
                case_rows.append(dict(case=c['case'],phase=phase,scene=c['scene'],GT_id=c['GT_id'],mode=label,event_frame=c['frame'],original_frame=c['original_event_frame'],previous_matched_frame=None if not prev else prev[-1]['frame'],previous_matched_ID=None if not prev else prev[-1]['track_id'],event_matched_ID=None if at is None else at['track_id'],event_IDSW=False if at is None else at['IDSW'],window_IDSW=sum(r['IDSW'] for r in window),window_GT_frames=windowGT,window_matched_frames=len(window),window_missed_GT_frames=windowGT-len(window),GT_switches_entire_sequence=sum(r['IDSW'] for r in seq),combined_IDSW=globalrow['IDSW'],combined_IDF1=globalrow['IDF1'],combined_HOTA=globalrow['HOTA'],correction_present=runtime['DROP']['correction_was_present'],target_elapsed=None if details is None else details['elapsed'],target_dx_effective=None if details is None else details['dx'],target_dy_effective=None if details is None else details['dy'],target_correction_pixels=None if details is None else details['correction_pixels']))
            # A no-op intervention must preserve the complete ON output, not just the event frame.
            if not runtime['DROP']['correction_was_present']:
                a=OUT/'tracking'/phase/'MOT17/trackers'/f's{plan["seed"]}_r640_a025'/'data'/f'{c["scene"]}.txt';b=OUT/'tracking'/phase/'MOT17/trackers'/f's{plan["seed"]}_r640_drop_{c["case"]}'/'data'/f'{c["scene"]}.txt';assert a.read_bytes()==b.read_bytes()
    n.write(OUT/'intervention_tracking.csv',rows);n.write(OUT/'case_summary.csv',case_rows);n.save(OUT/'metric_checks.json',dict(all_OFF_ON_native_metrics_exact_archives=True,all_actual_IDSW_events_recomputed=True,all_independent_identity_oracles_pass=True,no_op_interventions_exact_ON=True,checkpoint_unchanged=n.digest(Path(plan['checkpoint']['path']))==plan['checkpoint']['sha256']));print('CASE METRICS COMPLETE',flush=True)
if __name__=='__main__':main()
