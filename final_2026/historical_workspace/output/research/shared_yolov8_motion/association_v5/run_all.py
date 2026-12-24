"""Reproduce or resume the actual-lost association experiment, retaining results."""
import subprocess
import sys
import protocol as p


def execute(script, args=None):
    args = args or []
    log = p.OUT / (script.removesuffix('.py') + ('_' + args[-1] if args else '') + '.log')
    print('RUN', script, args, 'log', log, flush=True)
    with log.open('w') as f:
        subprocess.run([sys.executable, str(p.HERE / script), *args], stdout=f,
                       stderr=subprocess.STDOUT, check=True)


def main():
    p.OUT.mkdir(parents=True, exist_ok=True)
    if not (p.OUT / 'collection_checks.json').exists():
        execute('collect.py')
    if not (p.OUT / 'test_checks.json').exists():
        execute('test_association.py')
    if not all((p.OUT / 'models' / f'{arm}_s{seed}/summary.json').exists() for arm in p.ARMS for seed in p.SEEDS):
        execute('train.py')
    for phase in ['validation', 'evaluation']:
        execute('tracking.py', ['--phase', phase])
    execute('audit.py')
    execute('replay_recovery.py')
    execute('audit_claimed_people.py')
    execute('make_report.py')
    print(p.OUT / 'report_my.html')


if __name__ == '__main__':
    main()
