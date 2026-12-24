from pathlib import Path
import sys,json,shutil
import pandas as pd,numpy as np
H=Path(__file__).resolve().parent;R=H/'received';DEST=H/'verified/native_recheck'
sys.path.insert(0,str(Path('output/colab_v138_t4/bundle/code').resolve()))
from evaluate_colab import evaluate
checks=[]
for source in sorted(R.glob('repeat_1/fresh/cuda/*')):
 if not (source/'COMPLETE.json').exists():continue
 out=DEST/source.name
 for f in ['STARTED.json','COMPLETE.json','plan_lock.json','layout.json','methods.json']:
  p=out/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/f,p)
 for r in json.loads((source/'COMPLETE.json').read_text())['files']:
  f=Path(r['path']);p=out/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/f,p);shutil.copy2((source/f).with_suffix('.json'),p.with_suffix('.json'))
 evaluate(out)
 actual=pd.read_csv(out/'tracking/full/metrics.csv')
 for rep in ['repeat_1','repeat_2']:
  saved=pd.read_csv(R/rep/'fresh/cuda'/source.name/'tracking/full/metrics.csv')
  assert actual.shape==saved.shape
  for c in actual:
   if c in ['sequence','variant']:assert actual[c].tolist()==saved[c].tolist()
   else:assert np.allclose(actual[c],saved[c],rtol=0,atol=1e-10),(rep,source.name,c)
  checks.append(dict(repeat=rep,method=source.name,rows=len(actual),all_native_metrics_equal=True))
(H/'verified/native_recheck.json').write_text(json.dumps(checks,indent=2));print('Native whole-sequence metric checks passed for',len(checks),'method/repeat comparisons')
