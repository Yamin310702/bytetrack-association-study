"""Observe the first three frames without changing either association rule."""
import csv,importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
r=load('official_startup_context',HERE/'run.py')
c=load('custom_startup_context',r.ROOT/'custom_opencv_tracker/tracker.py')
events=[];summary=[]
for scene,info in r.split.items():
 r.base.BaseTrack._count=0
 official=r.mod.BYTETracker(SimpleNamespace(**r.env['shared_settings'][scene]),frame_rate=30)
 custom=c.Tracker('fixed-010',buffer=info['fps'])
 with np.load(r.ARCH/'cache'/(scene+'.npz')) as f:raw,offsets=f['boxes'],f['offsets']
 for frame in range(1,4):
  segment=raw[offsets[frame-1]:offsets[frame]].copy();inp=np.c_[segment[:,:4],segment[:,4]*segment[:,5]]
  scale=min(800/info['height'],1440/info['width']);norm=inp.copy();norm[:,:4]/=scale
  snapshot=dict(sequence=scene,local_frame=frame,original_frame=info['first_original_frame']+frame-1,
    high_ge060=int((norm[:,4]>=.6).sum()),official_birth_ge070=int((norm[:,4]>=.7).sum()),
    custom_confirmed_before=sum(t.confirmed for t in custom.tracks),custom_tentative_before=sum(not t.confirmed for t in custom.tracks),
    official_confirmed_before=sum(t.is_activated for t in official.tracked_stracks),official_unconfirmed_before=sum(not t.is_activated for t in official.tracked_stracks))
  plain_c=c.assign;plain_o=r.matching.linear_assignment
  def ca(tracks,dets,pred,min_iou,min_scores):
   pairs=plain_c(tracks,dets,pred,min_iou,min_scores)
   events.append(dict(sequence=scene,frame=frame,tracker='custom',stage='high' if min_iou==.3 else 'low',
     tracks=[dict(id=t.id,confirmed=t.confirmed,last_seen=t.last_seen) for t in tracks],
     detection_scores=[float(d.score) for d in dets],pairs=[list(p) for p in pairs]))
   return pairs
  def oa(cost,thresh):
   result=plain_o(cost,thresh);stage={.9:'high',.5:'low',.7:'unconfirmed'}[thresh]
   events.append(dict(sequence=scene,frame=frame,tracker='official',stage=stage,cost_shape=list(cost.shape),
     cost_limit=thresh,pairs=result[0].tolist()))
   return result
  c.assign=ca;r.matching.linear_assignment=oa
  try:
   custom_out=custom.update([c.Detection(v[:4].astype(float),float(v[4])) for v in norm if v[4]>=.1])
   official_out=official.update(inp,[info['height'],info['width']],[800,1440])
  finally:c.assign=plain_c;r.matching.linear_assignment=plain_o
  snapshot.update(custom_outputs=len(custom_out),official_outputs=len(official_out));summary.append(snapshot)
r.writecsv(r.OUT/'startup_comparison.csv',summary)
(r.OUT/'startup_stage_traces.json').write_text(json.dumps(events,indent=2))
checks=json.loads((r.OUT/'checks.json').read_text());assert checks['all_seven_archives_exact']
counts={stage:0 for stage in ['high','low','unconfirmed']}
for e in csv.DictReader((r.OUT/'association_events.csv').open()):counts[e['stage']]+=1
report='OFFICIAL BYTETRACK FRESH REPLAY\n\n'
report+='PASS: pinned commit '+r.env['byte_revision']+' reconstructs the saved ablation source exactly after the documented compatibility/intervention edits.\n'
report+='PASS: all seven fresh official prediction files match their archived references byte-for-byte. Scope: 2,652 MOT17 half-validation frames. No YOLO inference or detector training was rerun.\n'
report+='Dependencies: LAP 0.5.13, cython_bbox 0.1.5, installed locally. NumPy float aliases replaced; tracker decisions unchanged.\n\n'
report+='COMMON REPRODUCING WRAPPER: constructor frame_rate=30; track_buffer equals the per-scene archived argument (source FPS). Multiple area/aspect filters produce identical outputs here, so archive outputs alone do not identify those settings uniquely. See replay_checks.json.\n\n'
report+='ASSOCIATION MATCH EVENTS: '+str(counts)+'\nThe 48,030 rows are selected stage pairs, not unique people or GT-correct identities. Detection indices are local to each stage.\n\n'
report+='STARTUP TRACE: first three frames of all seven windows saved. At frame 1, custom births stay tentative and emit no output. Official frame-1 births activate immediately. At frame 2, those tracks therefore enter different pools. Official births use >=.70 while custom uses >=.60. This confirms an early lifecycle difference without claiming it explains the entire metric gap.\n\n'
report+='MEANING: the official archived baseline is now independently reproduced locally. The custom tracker is also reproducible, but is not yet equivalent to official ByteTrack. Same detector input is not enough to make state/association/lifecycle/output rules identical.\n\n'
report+='NEXT CONTROLLED WORK: isolate one compatibility difference per adapter, beginning with birth/first-frame activation and matching-pool order. Retain the original custom baseline and the reproduced official reference. Evaluate the entire sequence after each change. Do not treat raw track numbers or spatial matches as GT identity accuracy.\n\n'
report+='မြန်မာလို အကျဉ်းချုပ်\nOfficial ByteTrack ကို pinned source ဖြင့် တကယ်ပြန် run ပြီး scene ၇ ခုလုံးမှာ archived output နှင့် အတိအကျတူပါတယ်။ Detector ပြန် train မလုပ်ရပါဘူး။ ပထမ frame မှာ official က track ကို output ချက်ချင်းထုတ်ပြီး custom က နောက် frame confirmation ကိုစောင့်ပါတယ်။ Birth threshold လည်း 0.70 နှင့် 0.60 ကွာပါတယ်။ ဒါကြောင့် ဒုတိယ frame မှာ matching pool ကစပြီး မတူတော့ပါဘူး။ ဒီကွာခြားချက်တစ်ခုတည်းကြောင့် metric gap အားလုံး ဖြစ်တယ်လို့ မဆိုထားပါဘူး။ နောက်တစ်ဆင့်မှာ ကွာခြားချက်တစ်ခုစီကို သီးခြား adapter ဖြင့် ထိန်းချုပ်စမ်းရပါမယ်။\n'
(r.OUT/'report.txt').write_text(report)
print('PASS: fresh replay confirmed, startup traces and bilingual report saved.')
