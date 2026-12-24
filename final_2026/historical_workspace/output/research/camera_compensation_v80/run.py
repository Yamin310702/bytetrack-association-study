import boot as b
import subprocess,json
import csv
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=TORCH,phase=None):
 b.time_check();print('START',file,phase,flush=True);args=[python,str(b.HERE/file)]+([] if phase is None else ['--phase',phase]);log=b.HERE/(file[:-3]+('' if phase is None else '_'+phase)+'.log')
 with log.open('w') as h:subprocess.run(args,stdout=h,stderr=subprocess.STDOUT,check=True)
 print('FINISH',file,phase,flush=True)
def normalize_counts(phase):
 path=b.OUT/f'candidate_counts_{phase}.csv'
 with path.open() as h:reader=csv.DictReader(h);fields=reader.fieldnames;rows=list(reader)
 raw=path.with_name(path.stem+'_raw.csv')
 if not raw.exists():raw.write_bytes(path.read_bytes())
 n=0
 for r in rows:
  for k in fields:
   if k not in ['phase','sequence','seed','arm','stage'] and r[k]=='':r[k]='0';n+=1
 with path.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
 b.save(b.OUT/f'counter_csv_format_{phase}.json',dict(reason='Counter fields absent from a row mean zero; write explicit0 before frozen int parser.',raw_sha256=b.sha(raw),normalized_sha256=b.sha(path),blank_zero_cells=n,scientific_counts_models_settings_metrics_unchanged=True))
def main(finish=False):
 if not finish:
  b.verify() if (b.OUT/'plan.json').exists() else b.freeze()
  run('test_logic.py');run('register.py',phase='validation');run('replay.py',phase='validation');normalize_counts('validation');run('evaluate.py',NATIVE,'validation')
 else:b.verify();normalize_counts('validation')
 run('select_setting.py',NATIVE)
 b.save(b.OUT/'selection_lock.json',dict(sha256=b.sha(b.OUT/'selection.json'),fixed_before_comparison_registration=True,UTC=b.datetime.datetime.now(b.datetime.timezone.utc).isoformat()))
 if json.loads((b.OUT/'selection.json').read_text())['selected'] is not None:
  run('register.py',phase='comparison');run('replay.py',phase='comparison');normalize_counts('comparison');run('evaluate.py',NATIVE,'comparison')
 run('report.py',NATIVE);run('verify.py',NATIVE)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--finish-validation',action='store_true');main(a.parse_args().finish_validation)
