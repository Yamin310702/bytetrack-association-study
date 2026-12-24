from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;V15=HERE.parent/'professor_ablation_v15';sys.path.insert(0,str(V15))
import protocol as source
assert Path(source.__file__).resolve()==V15/'protocol.py'
sys.path.insert(0,str(HERE))
OUT=HERE/'results';SEEDS=source.SEEDS
save,write,digest=source.save,source.write,source.digest
def freeze():
    plan=dict(task='Find first semantic-association divergence motion off/on and test one-frame interventions;no retraining or parameter tuning.',
        scope='All3 joint V15 seeds x both evaluation windows02/10;6 predetermined cases. First changed track/detection update or birth,not first changed IoU value. Stage-only changes noted separately.',
        prestate='Track IDs,confirmation/lifecycle,lastseen,box,KF x/P/R,full observation history must be identical before the first semantic fork.',
        controls=['off:motion disabled throughout','on:motion enabled throughout','skip_first:on except all corrections disabled at first fork frame','pulse_first:off except apply all on-corrections at first fork frame'],
        attribution='From identical OFF prestate:apply each individual correction and remove each one from full correction set;one-step sufficient/necessary evidence only.',
        replay='Same frozen checkpoint+640detections+images as V15. Off/on full exports must exactly reproduce archivedV15;counterfactuals own causal histories after fork.',
        GT='Only offline interpretation of source/detection identity and official metrics. Never used for matching,intervention selection,or first-fork selection.',
        limitations='Previously seen development windows. A first fork can concern a distractor/unconfirmed track and need not explain all IDF1/HOTA loss. One-step causality is code-level,not universal biological/realworld causality.',
        source_tracker=str(source.reference.source.V10/'id_tracker.py'),source_sha256=digest(source.reference.source.V10/'id_tracker.py'),
        checkpoints=[r for r in json.loads((source.OUT/'checkpoints_frozen.json').read_text()) if r['arm']=='joint'],
        splits=json.loads((source.OUT/'layout.json').read_text())['splits']['evaluation'])
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:save(path,plan)
    layout=json.loads((source.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
    return plan
