"""Run/reproduce each compact-head experiment stage without silent overwrites."""
import subprocess
import sys
import config as c


def execute(script, args=None):
    args = args or []
    log = c.OUT / (script.removesuffix('.py') + ('_' + args[-1] if args else '') + '.log')
    print('RUN', script, args, 'log:', log, flush=True)
    with log.open('w') as f:
        subprocess.run([sys.executable, str(c.HERE / script), *args], stdout=f,
                       stderr=subprocess.STDOUT, check=True)


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    if not (c.OUT / 'cache_inventory.json').exists():
        execute('prepare.py')
    if not (c.OUT / 'test_checks.json').exists():
        execute('test_small.py')
    summaries = [c.OUT / 'models' / f'{arm}_s{seed}/summary.json' for arm in c.ARMS for seed in c.SEEDS]
    if not all(p.exists() for p in summaries):
        execute('train_small.py')
    for phase in ['validation', 'evaluation']:
        execute('track_small.py', ['--phase', phase])
    execute('audit.py')
    execute('make_report.py')
    print(c.OUT / 'report_my.html')


if __name__ == '__main__':
    main()
