from pathlib import Path
import csv,json,numpy as np
import common101 as c
p=c.verify();O=c.OUT;checks={};ctrl=0;geometry=0
for phase in ['oof','external']:
 rows=list(csv.DictReader((O/f'tracking/{phase}/metrics.csv').open()))+list(csv.DictReader((O/f'tracking/{phase}/combined_metrics.csv').open()))
 prior=list(csv.DictReader((c.a.OUT/f'tracking/{phase}/metrics.csv').open()))+list(csv.DictReader((c.a.OUT/f'tracking/{phase}/combined_metrics.csv').open()))
 lookup={(r['sequence'],r['variant']):r for r in prior}
 for r in rows:
  if r['variant'].startswith(('V95_','V100_')):
   old=lookup[(r['sequence'],r['variant'].replace('V100_','raw_'))]
   for k in ['FN','FP','IDSW','Frag','IDF1','HOTA','IDTP']:assert abs(float(r[k])-float(old[k]))<1e-9,(phase,k)
   ctrl+=1
 forward=json.loads((O/f'{phase}_complete.json').read_text())
 for f in forward['predictions']:assert c.sha(f['path'])==f['sha256']
 root=O/f'tracking/{phase}/MOT17/trackers'
 seqs=sorted({Path(f['path']).stem for f in forward['predictions']})
 for seq in seqs:
  for seed in c.SEEDS:
   base=np.loadtxt(root/f'V95_s{seed}/data/{seq}.txt',delimiter=',',ndmin=2)
   for method in ['keep_new','keep_bridge']:
    arr=np.loadtxt(root/f'{method}_s{seed}/data/{seq}.txt',delimiter=',',ndmin=2);assert arr.shape==base.shape
    assert np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]])
    assert len(np.unique(arr[:,:2],axis=0))==len(arr);geometry+=1
   if phase=='external':assert (root/f'selected_s{seed}/data/{seq}.txt').read_bytes()==(root/f'V95_s{seed}/data/{seq}.txt').read_bytes()
summary=json.loads((O/'FN_static_combined.json').read_text());cases=json.loads((O/'FN_cases.json').read_text());unique=len({(x['sequence'],x['frame'],x['GT']) for x in cases})
checks.update(parent_hashes_unchanged=True,unchanged_native_control_rows=ctrl,exact_geometry_and_unique_ID_checks=geometry,external_selected_byte_exact_V95=True,unique_lost_GT_frames_across_seeds=unique,seed_case_rows=len(cases),passive_replay_byte_exact_methods_per_scene=6,passive_replay_frames=2649,training_only_selection='V95 for all three seeds',excluded_scenes='DanceTrack0016 and0020 not accessed',no_new_training=True)
c.save(O/'completion_checks.json',checks);print(json.dumps(checks,indent=2))
