"""Finish current research job, waiting for the already-running trainer if needed."""
import subprocess
import sys
import time
import settings as s


def main():
    summaries = [s.OUT / 'models' / f'{arm}_s{seed}/summary.json' for arm in s.ARMS for seed in s.SEEDS]
    while not all(p.exists() for p in summaries):
        done = sum(p.exists() for p in summaries)
        print(f'Waiting for training: {done}/{len(summaries)} completed', flush=True)
        time.sleep(10)
    for script, args in [('tracking.py', ['--phase', 'validation']),
                         ('tracking.py', ['--phase', 'evaluation']),
                         ('audit.py', []), ('make_report.py', [])]:
        log = s.OUT / (script.removesuffix('.py') + ('_' + args[-1] if args else '') + '.log')
        with log.open('w') as f:
            subprocess.run([sys.executable, str(s.HERE / script), *args], stdout=f, stderr=subprocess.STDOUT, check=True)
        print(script, args, 'completed', flush=True)


if __name__ == '__main__':
    main()
