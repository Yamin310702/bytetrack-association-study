"""Reuse proven raw-head alpha runner without mutating earlier protocols."""
import assoc_config as q
from pathlib import Path
from types import SimpleNamespace
import json,argparse,importlib.util
def main(a):
    arm=a.arm or json.loads((q.OUT/'recommendation.json').read_text())['arm'];entries=[r for r in json.loads((q.OUT/'training_frozen.json').read_text()) if r['arm']==arm]
    adapter=q.OUT/'runnable_adapters'/arm;converted=[dict(alpha=.25,seed=r['seed'],path=r['path'],sha256=r['sha256']) for r in entries];q.save(adapter/'training_frozen.json',converted);q.save(adapter/'selection.json',dict(selected_alpha=.25))
    spec=importlib.util.spec_from_file_location('v18_video_impl',q.V17/'run_video.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.q=SimpleNamespace(OUT=adapter,source=q.source,digest=q.digest,write=q.write,save=q.save);a.train_alpha=.25;module.main(a)
    file=Path(a.output).with_suffix('.json');meta=json.loads(file.read_text());meta.update(training_arm=arm,experimental_development_model=True);file.write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input');g.add_argument('--frames-dir');p.add_argument('--start-index',type=int,default=1);p.add_argument('--fps',type=float,default=30);p.add_argument('--max-frames',type=int,default=0);p.add_argument('--seed',type=int,choices=q.SEEDS,default=q.SEEDS[0]);p.add_argument('--arm',choices=q.ARMS);p.add_argument('--motion-off',action='store_true');p.add_argument('--output',required=True);main(p.parse_args())
