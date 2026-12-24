"""Experimental trained matcher on user video; GT never used at runtime."""
import ce_config as q
from ce_network import Matcher
from ce_tracker import tracker_class
import argparse,importlib.util,json,torch
from pathlib import Path

def main(a):
    spec=importlib.util.spec_from_file_location('ce_base_video',q.V12/'run_video.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    if a.decoder_control:
        import ce_tracker,decoder_control
        ce_tracker.choose=decoder_control.consistent
    T=tracker_class();neural=None;modelname=a.arm if a.arm in ['baseline','untrained'] else f'{a.arm}_s{a.seed}';headsha=None
    if a.arm!='baseline':
        torch.manual_seed(q.SEEDS[0]);neural=Matcher()
        if a.arm!='untrained':
            path=q.OUT/'models'/modelname/'best.pt';headsha=q.digest(path);assert headsha==json.loads((q.OUT/'checkpoints_frozen.json').read_text())[modelname]
            neural.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict'])
        neural.eval().requires_grad_(False)
    def configured(fps,gamma,scorer):
        t=T(fps,gamma,scorer);t.neural=neural;t.nn_audits=[];return t
    runner.Tracker=configured;runner.main(a)
    path=Path(a.output).with_suffix('.json');info=json.loads(path.read_text());info.update(matcher=modelname,matcher_sha256=headsha,decoder_control=a.decoder_control,experimental_not_proven_better=True);path.write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input');g.add_argument('--frames-dir')
    p.add_argument('--start-index',type=int,default=1);p.add_argument('--fps',type=float,default=30);p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--preset',default=str(q.c.OUT/'recommended_tracking.json'));p.add_argument('--output',required=True);p.add_argument('--detection-only',action='store_true')
    p.add_argument('--arm',choices=['baseline','untrained','BCE','CE'],default='CE');p.add_argument('--seed',type=int,choices=q.SEEDS,default=q.SEEDS[0]);p.add_argument('--decoder-control',action='store_true');main(p.parse_args())
