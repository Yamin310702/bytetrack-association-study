"""Post-primary robustness check; report every fixed additional seed, no seed selection."""
import argparse,importlib.util,inspect,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);args=p.parse_args();assert args.seed in [20261125,20261126]
spec=importlib.util.spec_from_file_location('appearance_seed_context',HERE/'run.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
out=HERE/'results'/('seed'+str(args.seed));out.mkdir(exist_ok=True);data=out/'training_pairs.npz'
if not data.exists():data.symlink_to((HERE/'results/training_pairs.npz').resolve())
source=inspect.getsource(m.main).replace('20261124',str(args.seed));(out/'seed_main_adapter.py').write_text(source)
ns=dict(m.__dict__);ns.update(OUT=out,MODELS=HERE/'models'/('seed'+str(args.seed)))
exec(compile(source,str(out/'seed_main_adapter.py'),'exec'),ns);ns['main']()
(out/'robustness_protocol.json').write_text(json.dumps(dict(seed_base=args.seed,primary_seed_base=20261124,post_primary_sensitivity_check=True,report_all_seeds=True,independent_scene_splits_unchanged=True,no_best_seed_selection=True),indent=2))
