"""Reproduce the residual experiment or retain already-completed phases."""
import subprocess
import sys
import settings as s


def execute(script, arguments=None):
    arguments = arguments or []
    log = s.OUT / (script.removesuffix('.py') + ('_' + arguments[-1] if arguments else '') + '.log')
    print('RUN', script, arguments, 'log', log, flush=True)
    with log.open('w') as f:
        subprocess.run([sys.executable, str(s.HERE / script), *arguments], stdout=f,
                       stderr=subprocess.STDOUT, check=True)


def main():
    s.OUT.mkdir(parents=True, exist_ok=True)
    if not (s.OUT / 'data_inventory.json').exists():
        execute('collect.py')
    if not (s.OUT / 'test_checks.json').exists():
        execute('test_residual.py')
    summaries = [s.OUT / 'models' / f'{arm}_s{seed}/summary.json' for arm in s.ARMS for seed in s.SEEDS]
    if not all(p.exists() for p in summaries):
        execute('train_residual.py')
    for phase in ['validation', 'evaluation']:
        execute('tracking.py', ['--phase', phase])
    execute('audit.py')
    execute('make_report.py')
    print(s.OUT / 'report_my.html')


if __name__ == '__main__':
    main()
