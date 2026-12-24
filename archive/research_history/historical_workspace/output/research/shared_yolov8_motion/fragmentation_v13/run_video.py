"""Use the frozen V13 selected settings on a real video, without ground truth."""
import run as experiment
import importlib.util,json,argparse
from pathlib import Path

def main(a):
    spec=importlib.util.spec_from_file_location('v12_video_runner',experiment.V12/'run_video.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    preset=json.loads(Path(a.preset).read_text());T=experiment.tracker_class()
    def configured(fps,gamma,scorer):
        t=T(fps,gamma,scorer);t.config=experiment.replace(t.config,high_iou=preset['high_iou'],low_iou=preset['low_iou'],low_recovery_gap=preset['low_recovery_gap']);return t
    runner.Tracker=configured;runner.main(a)
    meta=Path(a.output).with_suffix('.json');data=json.loads(meta.read_text());data.update(high_iou=preset['high_iou'],low_iou=preset['low_iou'],low_recovery_gap=preset['low_recovery_gap']);meta.write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input');g.add_argument('--frames-dir')
    p.add_argument('--start-index',type=int,default=1);p.add_argument('--fps',type=float,default=30);p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--preset',default=str(experiment.HERE/'results_stage2/selected_preset.json'));p.add_argument('--output',required=True);p.add_argument('--detection-only',action='store_true');main(p.parse_args())
