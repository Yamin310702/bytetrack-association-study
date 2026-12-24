"""Offline descriptive helpers. These labels never enter tracker decisions."""
def gap_bucket(gap):
    if gap is None:return 'no_prior_match'
    if gap==0:return '0'
    if gap==1:return '1'
    if gap<=4:return '2–4'
    if gap<=15:return '5–15'
    if gap<=30:return '16–30'
    return '31+'

def prior_sources(gt_id, gt_history, track_latest, frame):
    """Every source was CLEAR-matched BEFORE this frame; do not use future GT."""
    sources=[]
    for tid,when in gt_history.get(gt_id,{}).items():
        assert when<frame
        latest=track_latest[tid];assert latest['frame']<frame
        sources.append(dict(track_id=tid,last_correct_match_frame=when,
                            frames_since_correct_match=frame-when,
                            last_native_GT=latest['gt_id'],
                            last_native_match_frame=latest['frame'],
                            last_native_match_is_other_person=latest['gt_id']!=gt_id))
    return sorted(sources,key=lambda s:(-s['last_correct_match_frame'],s['track_id']))

def evidence(gt_id,snapshot,owner):
    recent=[owner(f,b) for f,b,_ in snapshot['history'][-2:]]
    gallery=owner(snapshot['gallery_frame'],snapshot['gallery_box']) if snapshot['gallery_frame'] is not None and snapshot['gallery_box'] is not None else None
    strict=len(recent)==2 and recent[0]==recent[1]==gallery==gt_id
    known=[x for x in recent+[gallery] if x is not None]
    conflict=any(x!=gt_id for x in known)
    return dict(recent_observation_owners=recent,gallery_owner=gallery,
                source_evidence='strict_same_person' if strict else 'conflicting_owner' if conflict else 'uncertain_owner')

def source_status(source,snapshot,retained):
    if source['last_native_match_is_other_person']:return 'last_matched_other_person'
    if source['track_id'] not in retained:return 'expired_or_removed'
    return 'retained_lost' if snapshot['state']=='lost' else 'retained_previously_tracked'
