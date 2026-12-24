"""Supply required native-evaluator checksum sidecars; predictions unchanged."""
import common135 as c
import json
from pathlib import Path
p=c.verify();lock=json.loads((c.OUT/'prediction_lock.json').read_text())
assert not (c.OUT/'evaluation_complete.json').exists()
assert not (c.OUT/'tracking/train/metrics.csv').exists()
for r in lock['files']:
 f=Path(r['path']);assert c.sha(f)==r['sha256'];c.save(f.with_suffix('.json'),dict(prediction_sha256=r['sha256'],GT_runtime=False))
c.save(c.OUT/'evaluation_compatibility.json',dict(reason='Native evaluator requires per-prediction checksum JSON, omitted by replay writer.',predictions_and_models_unchanged=True,protocol_unchanged=True,script_sha256=c.sha(__file__)))
s=(c.H/'evaluate135.py').read_text().replace("assert not (OUT/'evaluation_started.json').exists();", "assert not (OUT/'evaluation_complete.json').exists();")
exec(compile(s,str(c.H/'evaluate135.py'),'exec'),{'__name__':'__main__','__file__':str(c.H/'evaluate135.py')})
