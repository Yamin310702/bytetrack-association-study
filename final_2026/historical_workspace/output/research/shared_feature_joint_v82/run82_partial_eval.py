"""Early format/metric check on completed scenes; does not select/tune anything."""
import bootstrap82 as b
import sys,json,shutil
scene=sys.argv[1];assert scene in ['MOT17-05-FRCNN','MOT17-11-FRCNN'];root=b.OUT;job=root/'jobs'/f'joint_motion_{scene}'
for name in ['V71','frozen_motion']:
 method=f'{name}_s20261201';dest=job/'tracking/validation/MOT17/trackers'/method/'data';dest.mkdir(parents=True,exist_ok=True)
 for suffix in ['.txt','.json']:shutil.copyfile(root/'tracking/validation/MOT17/trackers'/method/'data'/(scene+suffix),dest/(scene+suffix))
(job/'methods.json').write_text(json.dumps([f'{a}_s20261201' for a in ['V71','frozen_motion','joint_detector','joint_motion']],indent=2))
b.OUT=job
import evaluate82
evaluate82.main()
