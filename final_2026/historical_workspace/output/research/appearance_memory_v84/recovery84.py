"""Offline-only GT visibility episodes and ID continuity. Never imported by tracker."""
import bootstrap84 as c
import numpy as np,csv,json,collections
read=lambda f:list(csv.DictReader(f.open()))
def episodes(p):
 parent=c.b.c.verify();ep=[];excluded=collections.Counter()
 for e in parent['full_inputs']:
  seq=e['sequence'];first=p['boundaries'][seq]+1;last=e['info']['validation_frames'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);valid=gt[(gt[:,6]!=0)&(gt[:,7]==1)]
  for gid in sorted(set(valid[:,1].astype(int))):
   rr=valid[valid[:,1]==gid];rr=rr[np.argsort(rr[:,0])];j=0
   while j<len(rr):
    if rr[j,8]>=.5:j+=1;continue
    a=j;b=j
    while b+1<len(rr) and rr[b+1,0]==rr[b,0]+1 and rr[b+1,8]<.5:b+=1
    j=b+1
    if j>=len(rr) or rr[j,0]!=rr[b,0]+1 or rr[j,8]<.5:excluded['no_contiguous_clear_return']+=1;continue
    ret=int(rr[j,0]);start=int(rr[a,0]);end=int(rr[b,0])
    if ret<first or ret>last:excluded['return_outside_evaluation']+=1;continue
    if a==0 or rr[a-1,0]!=start-1 or rr[a-1,8]<.5:excluded['no_contiguous_clear_before']+=1;continue
    before=int(rr[a-1,0])
    if before<first:excluded['pre_anchor_outside_evaluation']+=1;continue
    available={int(r[0]) for r in rr}
    if ret+4>last or any(ff not in available for ff in range(ret,ret+5)):excluded['insufficient_five_frame_GT_followup']+=1;continue
    pre=[int(r[0]) for r in rr if max(first,before-4)<=r[0]<=before and r[8]>=.5];key=f'{seq}:{gid}:{start}:{ret}';ep.append(dict(episode=key,scene=seq,GT=gid,low_start=start,low_end=end,return_frame=ret,before_frame=before,pre_frames=pre,visibility_frames=end-start+1,min_visibility=float(rr[a:b+1,8].min()),bucket='1-4' if end-start+1<=4 else '5-14' if end-start+1<=14 else '15-30' if end-start+1<=30 else '31+'))
 return ep,excluded

def main():
 p=c.verify();eps,excluded=episodes(p);methods=json.loads((c.OUT/'methods.json').read_text());matches=read(c.OUT/'tracking/validation/CLEAR_matches.csv');byGT={m:{} for m in methods};byTrack={m:{} for m in methods}
 for r in matches:
  m=r['variant'];seq=r['sequence'];f=int(r['frame'])+p['boundaries'][seq];g=int(r['gt_id']);tid=int(r['track_id']);byGT[m][seq,g,f]=tid;byTrack[m][seq,tid,f]=g
 records=[];lookup={}
 for m in methods:
  mm=byGT[m];tm=byTrack[m]
  for ep in eps:
   seq=ep['scene'];gid=ep['GT'];pre=[(f,mm[seq,gid,f]) for f in ep['pre_frames'] if (seq,gid,f) in mm];post=[(f,mm[seq,gid,f]) for f in range(ep['return_frame'],ep['return_frame']+5) if (seq,gid,f) in mm];anchor,old=pre[-1] if pre else (None,None);ret,new=post[0] if post else (None,None);handoff=old is not None and any((seq,old,f) in tm and tm[seq,old,f]!=gid for f in range(ep['low_start'],ep['return_frame']+5));same=old is not None and new==old;category='no_anchor' if old is None else 'unrecovered' if new is None else 'safe_same_ID' if same and not handoff else 'same_ID_after_handoff' if same else 'new_or_different_ID';baseline_missed=any((seq,gid,f) not in byGT['V82'] for f in range(ep['low_start'],ep['low_end']+1));r=dict(method=m,**{k:v for k,v in ep.items() if k!='pre_frames'},anchor_frame=anchor,old_ID=old,first_return_match=ret,new_ID=new,old_ID_handoff=handoff,category=category,safe_same=category=='safe_same_ID',baseline_missed_during_low_visibility=baseline_missed);records.append(r);lookup[m,ep['episode']]=r
 summary=[]
 for m in methods:
  for bucket in ['ALL','1-4','5-14','15-30','31+']:
   rr=[r for r in records if r['method']==m and (bucket=='ALL' or r['bucket']==bucket)];cnt=collections.Counter(r['category'] for r in rr);anchor=sum(r['old_ID'] is not None for r in rr);safe=cnt['safe_same_ID'];summary.append(dict(method=m,bucket=bucket,GT_episodes=len(rr),anchorable=anchor,safe_same_ID=safe,new_or_different_ID=cnt['new_or_different_ID'],unsafe_same_ID=cnt['same_ID_after_handoff'],unrecovered=cnt['unrecovered'],no_anchor=cnt['no_anchor'],handoff_episodes=sum(r['old_ID_handoff'] for r in rr),safe_pct_all_episodes=100*safe/len(rr) if rr else None,safe_pct_anchorable=100*safe/anchor if anchor else None))
 paired=[];failures=[]
 for m in methods:
  if m=='V82':continue
  for subset in ['ALL_GT_episodes','baseline_missed_subset']:
   common=[]
   for ep in eps:
    a=lookup['V82',ep['episode']];b=lookup[m,ep['episode']]
    if a['old_ID'] is None or b['old_ID'] is None:continue
    if subset=='baseline_missed_subset' and not a['baseline_missed_during_low_visibility']:continue
    common.append((a,b))
   base=sum(a['safe_same'] for a,b in common);new=sum(b['safe_same'] for a,b in common);improved=sum(not a['safe_same'] and b['safe_same'] for a,b in common);regressed=sum(a['safe_same'] and not b['safe_same'] for a,b in common);paired.append(dict(method=m,subset=subset,common_anchor_episodes=len(common),V82_safe=base,candidate_safe=new,improved=improved,regressed=regressed,V82_safe_pct=100*base/len(common) if common else None,candidate_safe_pct=100*new/len(common) if common else None))
   if subset=='ALL_GT_episodes':
    for a,b in common:
     if a['safe_same']!=b['safe_same'] or b['old_ID_handoff'] and not a['old_ID_handoff']:failures.append(dict(method=m,episode=a['episode'],scene=a['scene'],GT=a['GT'],return_frame=a['return_frame'],bucket=a['bucket'],V82_category=a['category'],candidate_category=b['category'],V82_oldID=a['old_ID'],candidate_oldID=b['old_ID'],candidate_newID=b['new_ID'],candidate_handoff=b['old_ID_handoff'],change='improved' if b['safe_same'] and not a['safe_same'] else 'regressed' if a['safe_same'] and not b['safe_same'] else 'extra_handoff'))
 c.write(c.OUT/'occlusion_episodes.csv',records);c.write(c.OUT/'occlusion_summary.csv',summary);c.write(c.OUT/'paired_recovery.csv',paired)
 if failures:c.write(c.OUT/'changed_recovery_cases.csv',failures)
 c.save(c.OUT/'episode_definition.json',dict(GT_episode_count=len(eps),excluded_segments=dict(excluded),definition='Consecutive GT visibility<.5, contiguous clear>=.5 before and after. Return in evaluation, full5GTframesfollowup. No annotation gaps interpreted as occlusion. OldIDfromlastCLEARmatchin5clearpreframes; firstreturnmatchwithin5frames; safeIDrequiresnohandoffofoldIDtootherGT during lowsegment+followup.',same_ID_may_mean_continuity_not_actual_loss=True,baseline_missed_subset_is_common_GT_cohort=True,GT_offline_only=True,no_bootstrap_or_independence_claim=True));print('GT EPISODES',len(eps),'exclusions',dict(excluded));print([r for r in summary if r['bucket']=='ALL']);c.verify()
if __name__=='__main__':main()
