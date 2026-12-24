"""Require the same single T4 in all processes, then use unchanged native summary."""
from pathlib import Path
import argparse,json
import summarize

def check_hardware(root):
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    assert protocol['platform']=='Kaggle' and protocol['visible_GPU_count']==1 and protocol['CUDA_VISIBLE_DEVICES']=='0'
    paths=[root/'reference']+[root/f'repeat_{r}'/arm for r in range(1,5) for arm in ['official','combined']]
    records=[]
    for path in paths:
        row=json.loads((path/'single_T4_guard.json').read_text())
        assert row['CUDA_VISIBLE_DEVICES']=='0' and row['visible_CUDA_device_count']==1 and row['selected_logical_device']=='cuda:0' and 'T4' in row['GPU_name']
        assert row['UUID_match_verified'] and row['normalized_GPU_UUID']==protocol['normalized_GPU_UUID']
        assert row['physical_GPU_index']==protocol['physical_GPU_index']
        assert row['physical_GPU_UUID']==protocol['physical_GPU_UUID'],'GPU changed: these passes cannot form one same-T4 study.'
        records.append(dict(run=str(path.relative_to(root)),**row))
    return dict(platform='Kaggle',same_physical_T4_all_9_processes=True,single_visible_GPU_every_process=True,
                no_multi_GPU_or_distributed_execution=True,physical_GPU_UUID=protocol['physical_GPU_UUID'],runs=records)

def main(root):
    root=Path(root).resolve();hardware=check_hardware(root)
    summarize.main(root)
    (root/'summary/KAGGLE_HARDWARE_CHECKS.json').write_text(json.dumps(hardware,indent=2))
    report=root/'summary/REPORT.md'
    report.write_text(report.read_text()+'\nPlatform: Kaggle; one physical NVIDIA T4 ('+hardware['physical_GPU_UUID']+'), cuda:0 only. The second Kaggle GPU was not used. All reference/performance processes passed hardware identity checks. These are Kaggle-session results; do not pool runtime/RSS/VRAM with earlier Colab sessions.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)
