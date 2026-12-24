from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'age_relink_v125'));import common125 as source
save=source.save;write=source.write;sha=source.sha;module=source.module
CONFIGS={'noop_offline':None,'motion_r025':.25,'motion_r050':.5,'motion_r100':1.}
def freeze():
 if (OUT/'plan.json').exists():return verify()
 old=source.verify();p={k:old[k] for k in ['scenes','train_end','frames','seeds','primary_seed','archives','excluded']}
 p.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),step=6,configs=CONFIGS,eligible=['motion_r025','motion_r050','motion_r100'],diagnostic_default='motion_r050',
 objective='Separate OFFLINE appearance-free endpoint-motion tracklet linking baseline. NotofficialAFLink,nottrainedAFLinknetwork;no newtraining/externalweights. Nevercombinewithstep5selectedconfig.',
 source='OriginalarchivedV95OOFpredictionsfromV119,notstep5outputs. WholepublicIDtrajectoryisasingletrackletincludinginternalgaps;never splitIDsorrepairwithin-trackhandoffs. SamefrozenYOLOobservationsasonlinebaseline. Offlinehasfuturelookahead:knowwholetrackletendandfirsttargetobservations,notonline/real-time.',
 algorithm='ForpublicIDtrackletwith>=3observations, fitlinearcentervelocity to up to5endpointobservationswithin1second. Sourceend<targetstart;missinggap0..fps,WHratios.5..2. Predictforwardsourceend->targetstartandbackwardtargetstart->sourceend;d=maxL2errornormalizedbyaverageboxWH. Gate d<=radius(.25/.5/1);reward=1-d/radius-.1*gap_seconds. Solveone-to-oneownHungarianwithnomatch0. For each selectededge,re-solvewithedgeforbidden;keepitonlyiftheglobaloptimalobjectivefallsby>=.1. Robustsubsetofinitialassignment;donotrefillrejectededges. Strictforwardtimeensuresacyclicpaths;mergewholepathsunderheadID. Noappearance/confidence/GTfeatures,interpolation,boxediting,droppingornewboxes.',
 selection='All3seeds every scene AND combinedFN<=V95,IDSW<=V95,IDF1>=V95;strictprimarycombinedIDSWlower. FP,HOTA,Fragallreported. Amongpassing lowerprimaryIDSW,largerminimumIDF1delta,smallerradius. ElseOFFretainV95. No extra gap/radius/margin/window/size fitting afteroutcomes.',
 evaluation='Nativefull-sequencecomparisonOFFLINEreportedseparatelyfromONLINE. Sameboxesallrowsverified;IDrelabelingcanalteridentity-awareCLEARFN/FPmatching,so measureall5metricsnotassumeinvariance. AllpredictionhashlockedbeforeGT. NoDanceTrackimages/GT/inference/tuningincluding0016/0020. Repeated974TRAINprefixdevelopment,notindependenttest.',
 references=[dict(title='StrongSORT: Make DeepSORT Great Again',url='https://arxiv.org/abs/2202.13514',role='Conceptual background: AFLink is a learned appearance-free global link model. This experiment uses a simpler training-free linear-motion baseline, NOTAFLinkreproduction.'),dict(url='https://github.com/dyhBUPT/StrongSORT',role='OfficialAFLinkreference;no pretrainednetworkorcodeimportedintoourlinker.')],
 source_plan_sha256=sha(source.OUT/'plan.json'),codes={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',p);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json'),before_any_trial=True));return p
def verify():
 source.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(source.OUT/'plan.json')==p['source_plan_sha256']
 for f,h in p['codes'].items():assert sha(H/f)==h
 return p
