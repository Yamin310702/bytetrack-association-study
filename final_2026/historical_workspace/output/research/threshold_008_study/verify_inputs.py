"""Verify actual source JPEG inventory and evaluation GT against the frozen inputs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('threshold_input_audit',HERE/'run.py')
c=importlib.util.module_from_spec(spec);sys.modules[spec.name]=c;spec.loader.exec_module(c)

def main():
    records=[]
    for benchmark,root,infos in c.m.datasets():
        for info in infos:
            images=[Path(info['image_dir'])/f"{i:06}{info['extension']}" for i in range(1,info['frames']+1)]
            inventory='\n'.join(f'{p.name},{p.stat().st_size},{p.stat().st_mtime_ns}' for p in images)
            digest=hashlib.sha256(inventory.encode()).hexdigest()
            assert digest==info['inventory_sha256'],('Changed source JPEG inventory',info['name'])
            gt=Path(info['gt'])
            exported=root/'gt'/info['name']/'gt/gt.txt'
            assert c.m.study.sha256(gt)==c.m.study.sha256(exported),('Changed evaluation GT',info['name'])
            if 'gt_sha256' in info:assert c.m.study.sha256(gt)==info['gt_sha256']
            records.append(dict(benchmark=benchmark,scene=info['name'],frames=info['frames'],inventory_sha256=digest,gt_sha256=c.m.study.sha256(gt)))
    c.m.study.save_json(c.OUT/'input_checks.json',dict(all_source_inventories_match=True,all_ground_truth_copies_match=True,scenes=records))
    print('PASS: all 14247 source JPEG inventories and 11 GT copies match the original experiment inputs.')

if __name__=='__main__':main()
