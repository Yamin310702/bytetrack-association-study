from pathlib import Path
import sys,json,datetime,gzip,pickle,configparser,os
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'expanded_safe_override_v111'));import common111 as parent
# Same fixed V110 feature/model/loss stack. Add existing project TRAIN DanceTrack videos only.
a=parent.a;BASE=parent.BASE;SEEDS=parent.SEEDS;save=parent.save;write=parent.write;sha=parent.sha;module=parent.module
OLD=[r['sequence'] for r in parent.inputs()];NEW=['dancetrack0001','dancetrack0002','dancetrack0006'];NEWROOT=ROOT.parents[1]/'data/external/dancetrack_fresh_train_v55/train'
def inputs():
 rr=parent.inputs()
 for seq in NEW:
  cf=configparser.ConfigParser();cf.read(NEWROOT/seq/'seqinfo.ini');s=cf['Sequence'];rr.append(dict(sequence=seq,images=str(NEWROOT/seq/s['imDir']),GT=str(NEWROOT/seq/'gt/gt.txt'),info=dict(fps=float(s['frameRate']),validation_frames=int(s['seqLength'])),frame_digits=8))
 return rr
def cache(phase,seq):return str(OUT/'cache'/f'{seq}.npz') if phase=='oof' and seq in NEW else parent.cache(phase,seq)
def frames(phase,seq):
 if phase=='oof' and seq in NEW:
  with gzip.open(OUT/'traces'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:r=pickle.load(h)
    except EOFError:break
    yield r['baseline_frame'],r['baseline_high']
 else:yield from parent.frames(phase,seq)
def base_path(phase,seq):return parent.base_path('external',seq) if seq in NEW else parent.base_path(phase,seq)
def reference_predictions(phase,seq,name):return OUT/f'tracking/mining/MOT17/trackers/{name}/data/{seq}.txt' if phase=='oof' and seq in NEW else parent.reference_predictions(phase,seq,name)
def common_gt():
 root=OUT/'common_gt'
 for r in inputs():
  seq=r['sequence'];source=Path(r['GT']);folder=root/seq/'gt';folder.mkdir(parents=True,exist_ok=True)
  for target,src in [(folder/'gt.txt',source),(folder.parent/'seqinfo.ini',source.parents[1]/'seqinfo.ini')]:
   if not target.exists():target.symlink_to(src)
   assert target.resolve()==src.resolve()
 return root

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=parent.verify();ii=inputs();q={k:p[k] for k in ['base_seed','seeds','selected','excluded','reference','training','runtime','selection','evaluation','checkpoint','checkpoint_sha256','rank_checkpoint','rank_sha256']};q.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scenes=[r['sequence'] for r in ii],train_end={r['sequence']:r['info']['validation_frames'] for r in ii},training_GT_root=str(common_gt()),old_scenes=OLD,new_scenes=NEW,parent_plan_sha256=sha(parent.OUT/'plan.json'),parent_data_sha256=sha(parent.OUT/'examples.pkl'),parent_model_lock_sha256=sha(parent.OUT/'model_lock.json'),new_inputs=[r for r in ii if r['sequence'] in NEW],additional_training_protection=['dancetrack0008','dancetrack0012','dancetrack0015'],collection='Data-only retrainingofV111/V110same706paramverifier. Keepall853legacyMOT17views;addexistingprojectTRAIN DanceTrack0001/0002/0006full3108frames. ThesearepreviouslystudiedTRAINdata,notindependent. FreshfrozenV82YOLO/OSNet/motionandV95/V108traceslockedbeforeGTlabels. SameconservativeGTidentityvsfuture-preservation-intentpolicylabels,twocausalaliasminers,exactdedup. Explicitlycounttrueknownboundaryimpostorsseparatelyfromintentnegatives. No0023/24/27training,no0016/0020imagesGT,noV67scenetuning.',new_head_OOF='10leave-one-scene-outfoldsperseed;normonlyfit9scenes;meanheldscenenewheadlossselectsepochandfullrefit. Allinheritedfeaturemodelsfrozenandpreviouslytrained;notindependentwhole-pipelinevalidation.',sources={f.name:sha(f) for f in H.glob('*.py')})
 assert not set(q['new_scenes'])&(set(q['selected'])|set(q['excluded'])|set(q['additional_training_protection']));save(OUT/'plan.json',q);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return q

def verify():
 parent.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(parent.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(parent.OUT/'examples.pkl')==p['parent_data_sha256'];assert sha(parent.OUT/'model_lock.json')==p['parent_model_lock_sha256'];assert sha(p['checkpoint'])==p['checkpoint_sha256'] and sha(p['rank_checkpoint'])==p['rank_sha256'];assert not set(p['scenes'])&(set(p['selected'])|set(p['excluded'])|set(p['additional_training_protection']))
 for f,h in p['sources'].items():assert sha(H/f)==h,(f,'changed')
 return p
if __name__=='__main__':print(freeze())
