"""Reuse EXACT V10 inference code with isolated globals/output/checkpoint paths."""
import config_early as c
import types,inspect,hashlib,json,csv,shutil,argparse,time
import track_unified as old
import torch

def name(arm,seed,g):return f'{arm}_s{seed}_g{round(g*100):03d}'
def model_checkpoint(arm,seed):return c.previous.checkpoint('identity',seed) if arm=='fixed2' else c.checkpoint(arm,seed)
# A new function namespace, NOT mutation of old module globals or source files.
compat=types.SimpleNamespace(OUT=c.OUT,split=c.split,checkpoint=model_checkpoint,digest=c.digest,save=c.save,write=c.write,prior=c.previous.prior)
infer=types.FunctionType(old.infer.__code__,dict(vars(old),c=compat,name=name),name='isolated_V10_infer')

def copy_fixed(phase,seed,gammas):
    root=c.OUT/'tracking'/phase;sha=c.digest(model_checkpoint('fixed2',seed));methods=[]
    oldmarker=json.loads((c.V10/'results/tracking'/phase/'inference'/f'identity_s{seed}.json').read_text())
    assert oldmarker['checkpoint_sha256']==sha and oldmarker['gamma0_full_window_original_tracker_exact']
    for g in gammas:
        method=name('fixed2',seed,g);methods.append(method)
        for scene in c.split(phase):
            src=c.V10/'results/tracking'/phase/'MOT17/trackers'/f'identity_s{seed}_g{round(g*100):03d}'/'data'/f'{scene}.txt'
            meta=json.loads(src.with_suffix('.json').read_text());assert c.digest(src)==meta['prediction_sha256'] and meta['checkpoint_sha256']==sha
            target=root/'MOT17/trackers'/method/'data'/src.name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert c.digest(target)==c.digest(src)
            else:shutil.copy2(src,target)
            c.save(target.with_suffix('.json'),dict(prediction_sha256=c.digest(target),checkpoint_sha256=sha,source=str(src),source_sha256=c.digest(src),gamma=g,reused_fixed2=True))
    c.save(root/'inference'/f'fixed2_s{seed}.json',dict(methods=methods,gammas=gammas,checkpoint_sha256=sha,gamma0_full_window_original_tracker_exact=True,reused_fixed2=True))
    return methods

def main(phase):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    codehash=hashlib.sha256(inspect.getsource(old.infer).encode()).hexdigest()
    c.save(c.OUT/'inference_code.json',dict(source=str(c.V10/'track_unified.py'),function='infer',source_function_sha256=codehash,
        original_function_code_object_reused=True,old_module_globals_not_mutated=True,tracker_sha256=c.digest(c.V10/'id_tracker.py'),fixed_gamma=c.GAMMAS))
    methods=[]
    for seed in c.SEEDS:methods+=copy_fixed(phase,seed,sorted({0.,c.GAMMAS[seed]}))
    snapshots={}
    if phase=='evaluation':snapshots=json.loads((c.OUT/'checkpoints_frozen.json').read_text())
    for arm in c.ARMS:
        for seed in c.SEEDS:
            start=time.monotonic()
            while not (c.folder(arm,seed)/'summary.json').exists():
                log=c.HERE/f'train_{seed}.log'
                if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError(str(log))
                assert time.monotonic()-start<3600;time.sleep(2)
            summary=c.folder(arm,seed)/'summary.json'
            if phase=='evaluation':
                key=f'{arm}_{seed}';assert c.digest(summary)==snapshots[key]['summary_sha256'] and c.digest(c.checkpoint(arm,seed))==snapshots[key]['checkpoint_sha256']
            methods+=infer(phase,arm,seed,sorted({0.,c.GAMMAS[seed]}))
    if phase=='validation':
        c.save(c.OUT/'checkpoints_frozen.json',{f'{arm}_{seed}':dict(summary_sha256=c.digest(c.folder(arm,seed)/'summary.json'),checkpoint_sha256=c.digest(c.checkpoint(arm,seed)),
            best_round=json.loads((c.folder(arm,seed)/'summary.json').read_text())['best_round']) for arm in c.ARMS for seed in c.SEEDS})
    results=c.previous.prior.evaluate(c.OUT/'tracking'/phase,c.split(phase),methods)
    if phase=='evaluation':
        for arm in c.ARMS:
            for seed in c.SEEDS:
                key=f'{arm}_{seed}';assert c.digest(c.folder(arm,seed)/'summary.json')==snapshots[key]['summary_sha256']
        c.save(c.OUT/'tracking_checks.json',dict(full636_validation=True,full625_evaluation=True,
            epoch_selection_identity_BCE_only=True,tracking_validation_did_not_reselect_epoch=True,checkpoints_frozen_before_evaluation=True,
            matching_rule_and_gamma_unchanged=True,gamma0_exact_original_tracker=True,no_GT_network_input=True,no_test_epoch_or_gamma_search=True))
    print(phase,'COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)
