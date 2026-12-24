from pathlib import Path
import sys,json,datetime,gzip,pickle,configparser
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'safe_override_v110'));import common110 as parent
# Keep inherited model/input imports fixed. Only collection coverage changes.
a=parent.a;BASE=parent.BASE;SEEDS=parent.SEEDS;save=parent.save;write=parent.write;sha=parent.sha;module=parent.module
OLD=['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN'];NEW=['MOT17-02-FRCNN','MOT17-09-FRCNN','MOT17-10-FRCNN','MOT17-13-FRCNN']
def inputs():
 old={r['sequence']:r for r in a.a.inputs()};root=Path(parent.verify()['training_GT_root']);rr=[]
 for seq in sorted(OLD+NEW):
  if seq in old:rr.append(old[seq]);continue
  cf=configparser.ConfigParser();cf.read(root/seq/'seqinfo.ini');s=cf['Sequence'];rr.append(dict(sequence=seq,images=str(root/seq/s['imDir']),GT=str(root/seq/'gt/gt.txt'),info=dict(fps=float(s['frameRate']),validation_frames=int(s['seqLength']))))
 return rr
def cache(phase,seq):return str(OUT/'cache'/f'{seq}.npz') if phase=='oof' and seq in NEW else a.cache(phase,seq)
def frames(phase,seq):
 if phase=='oof' and seq in NEW:
  with gzip.open(OUT/'traces'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:r=pickle.load(h)
    except EOFError:break
    yield r['baseline_frame'],r['baseline_high']
 else:yield from a.frames(phase,seq)
def base_path(phase,seq):return a.OUT/'models'/f's{BASE}'/(f'oof/{seq}.pt' if phase=='oof' and seq in OLD else 'full.pt')
def reference_predictions(phase,seq,name):
 if phase=='oof' and seq in NEW:return OUT/f'tracking/mining/MOT17/trackers/{name}/data/{seq}.txt'
 method=f'V95_s{BASE}' if name=='V95' else f'new_s{BASE}_b0' if phase=='oof' else f'raw_s{BASE}'
 return a.OUT/f'tracking/{phase}/MOT17/trackers/{method}/data/{seq}.txt'
def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=parent.verify();pp=a.V96.verify();ii=inputs();q={k:p[k] for k in ['base_seed','seeds','training_GT_root','selected','excluded','reference','training','runtime','selection','evaluation']};q.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scenes=[r['sequence'] for r in ii],train_end={r['sequence']:r['info']['validation_frames'] for r in ii},old_scenes=OLD,new_scenes=NEW,parent_plan_sha256=sha(parent.OUT/'plan.json'),parent_data_sha256=sha(parent.OUT/'examples.pkl'),parent_model_lock_sha256=sha(parent.OUT/'model_lock.json'),new_inputs=[r for r in ii if r['sequence'] in NEW],checkpoint=pp['checkpoint'],checkpoint_sha256=sha(pp['checkpoint']),rank_checkpoint=pp['rank_checkpoint'],rank_sha256=sha(pp['rank_checkpoint']),collection='Data-only V110 retraining:promote all7 MOT17 FRCNN physical train scenes to head TRAIN. Old04/05/11 and NEW-to-head02/09/10/13. Newscenes previously inspected in earlier development,NOT independent. Fresh exact frozenV82YOLO/OSNet/motion fullcausal traces on new4;GTlabels onlyafterpredictionslocked. Same twofrozenV95/V108aliasminers,features44/17,loss,60epochbudget,lr,seeds,biasgrid andsafetyconditions. Retainall436oldV110viewrows/features/labels exact;dedupnew. Unknownidentitykeptseparatefrompreservation-intentlabels. NoDanceTrackdataentersTRAIN.',new_head_OOF='7leave-one-scene-outfoldsperseed,normalizationfitonlyfittingscenes,meanheldscenelossselectsepochthenfullrefit. Inheritedfeaturemodels have prior training exposure;NEWHEADOOF only.',sources={f.name:sha(f) for f in H.glob('*.py')})
 save(OUT/'plan.json',q);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return q

def verify():
 parent.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(parent.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(parent.OUT/'examples.pkl')==p['parent_data_sha256'];assert sha(parent.OUT/'model_lock.json')==p['parent_model_lock_sha256'];assert sha(p['checkpoint'])==p['checkpoint_sha256'] and sha(p['rank_checkpoint'])==p['rank_sha256'];assert not set(p['selected'])&set(p['excluded'])
 for f,h in p['sources'].items():assert sha(H/f)==h,(f,'changed')
 return p
if __name__=='__main__':print(freeze())
