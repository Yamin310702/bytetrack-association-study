"""Execute one comparison task with one physical T4 visible, recording identity."""
from pathlib import Path
import argparse,csv,datetime,json,os,runpy,subprocess,sys
from gpu_identity import match_gpu_identity

ALLOWED={'classifier_checks.py','classifier_proof.py','classifier_benchmark.py','evaluate_runs.py','summarize_classifier.py'}

def gpu_record():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Freeze CUDA_VISIBLE_DEVICES=0 before importing torch.'
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one CUDA GPU must be visible.'
    assert 'T4' in torch.cuda.get_device_name(0),'This protocol requires an NVIDIA T4.'
    prop=torch.cuda.get_device_properties(0)
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'],text=True)
    identity=match_gpu_identity(getattr(prop,'uuid',None),inventory)
    return dict(platform='Kaggle',CUDA_VISIBLE_DEVICES='0',visible_CUDA_device_count=1,
                selected_logical_device='cuda:0',**identity,
                GPU_name=prop.name,total_memory_bytes=prop.total_memory,torch_version=str(torch.__version__),
                CUDA_version=torch.version.cuda,recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())

def main():
    p=argparse.ArgumentParser();p.add_argument('script',choices=sorted(ALLOWED));p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    record=gpu_record();code=Path(__file__).resolve().parent
    if '--out' in a.args:
        out=Path(a.args[a.args.index('--out')+1]).resolve();out.mkdir(parents=True,exist_ok=True)
        target=out/'single_T4_guard.json'
        if target.exists():
            previous=json.loads(target.read_text())
            assert previous['physical_GPU_UUID']==record['physical_GPU_UUID'],'The GPU changed since this run began.'
            assert previous['visible_CUDA_device_count']==1 and previous['CUDA_VISIBLE_DEVICES']=='0'
        else:target.write_text(json.dumps(record,indent=2))
    print('ONE T4:',record['physical_GPU_UUID'],record['GPU_name'],'visible=1; device=cuda:0',flush=True)
    sys.argv=[str(code/a.script),*a.args];runpy.run_path(str(code/a.script),run_name='__main__')

if __name__=='__main__':main()
