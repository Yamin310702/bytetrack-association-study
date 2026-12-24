"""Resume completed phases or reproduce in a new output folder, retaining logs."""
import subprocess
import sys
import common as a


def main():
    a.OUT.mkdir(parents=True, exist_ok=True)
    phases = [
        ('test_experiment.py', [], a.OUT / 'adapter_checks.json'),
        ('train_expanded.py', [], a.OUT / 'models/joint/summary.json'),
        ('inference.py', [], a.OUT / 'inference_checks.json'),
        ('evaluate.py', [], a.OUT / 'evaluation_checks.json'),
        ('diagnostics.py', [], a.OUT / 'diagnostic_replay_checks.json'),
        ('posthoc_lost_only.py', [], a.OUT / 'posthoc_frame_inventory.csv'),
        ('evaluate.py', ['--posthoc'], a.OUT / 'posthoc_evaluation_checks.json'),
        ('make_report.py', [], a.OUT / 'delivery_checks.json')]
    for script, arguments, completed in phases:
        if completed.exists():
            print(script, arguments, 'completed; retained', flush=True)
            continue
        log = a.OUT / (script.removesuffix('.py') + ('_posthoc' if arguments else '') + '.log')
        print('RUN', script, arguments, 'log:', log, flush=True)
        with log.open('w') as f:
            subprocess.run([sys.executable, str(a.HERE / script), *arguments], stdout=f,
                           stderr=subprocess.STDOUT, check=True)
    print(a.OUT / 'report_my.html')


if __name__ == '__main__':
    main()
