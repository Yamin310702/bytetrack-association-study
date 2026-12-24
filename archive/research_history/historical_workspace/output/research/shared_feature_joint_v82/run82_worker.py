"""Orchestration-only partition of unchanged locked inference, one detector/scene job.
No parameter, model, image, preprocessing, thread or metric change.
"""
import bootstrap82 as b
import sys,shutil,json
arm,scene=sys.argv[1:];assert arm in ['frozen_motion','joint_motion'];assert scene in ['all','MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN']
original=b.OUT;job=original/'jobs'/f'{arm}_{scene}';job.mkdir(parents=True,exist_ok=True)
for name in ['plan.json','freeze_lock.json']:shutil.copyfile(original/name,job/name)
if not (job/'models').exists():(job/'models').symlink_to(original/'models',target_is_directory=True)
b.OUT=job;original_verify=b.verify;original_parent=b.c.verify

def parent():
 p=original_parent();return {**p,'full_inputs':[e for e in p['full_inputs'] if scene=='all' or e['sequence']==scene]}
def verify():
 p=original_verify();return {**p,'arms':[arm]}
b.c.verify=parent;b.verify=verify
import infer82
infer82.main()
b.save(job/'worker_complete.json',dict(arm=arm,scene=scene,original_plan_sha256=b.sha(original/'plan.json'),original_infer_sha256=b.sha(b.HERE/'infer82.py'),scientific_settings_unchanged=True,CPU_threads=1,subset_only=True))
