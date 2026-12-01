"""Decide whether seed 47 is needed and then start the Achilles context comparison."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/parameter_optimization/sampling/achilles/reduced_delta10_delta20'
THRESHOLDS = {'joint_r2': .02, 'position_error_cm': 1., 'direction_bacc': .02}
SAMPLING_MODULE = 'codice.figura_2c_trial_safe.run_achilles_reduced_sampling'
CONTEXT_MODULE = 'codice.figura_2c_trial_safe.run_achilles_context_pilot'


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def comparisons(path):
    with path.open(newline='', encoding='utf-8') as stream:
        completed = [r for r in csv.DictReader(stream)
                     if r['seed'] in ('42', '44') and r['delta'] in ('0', '10') and r['n_folds']=='3']
    if len(completed) != 12:
        raise ValueError(f'Expected all 12 seed/condition pairs, got {len(completed)}')
    pairs = {}
    for row in completed:
        condition = tuple(row[key] for key in ('mode', 'architecture', 'delta'))
        if row['seed'] in pairs.setdefault(condition, {}):
            raise ValueError(f'Duplicate seed for {condition}')
        pairs[condition][row['seed']] = row
    checks = []
    for (mode, arch, delta), pair in pairs.items():
        for metric, tolerance in THRESHOLDS.items():
            a, b = [float(pair[seed]['reduced_'+metric]) for seed in ('42','44')]
            ea, eb = [float(pair[seed]['reduced_'+metric]) - float(pair[seed]['standard_'+metric])
                      for seed in ('42','44')]
            checks.append(dict(mode=mode, architecture=arch, delta=int(delta), metric=metric,
                               reduced_42=a, reduced_44=b, effect_42=ea, effect_44=eb,
                               gap=abs(a-b), paired_effect_gap=abs(ea-eb), tolerance=tolerance,
                               passed=max(abs(a-b),abs(ea-eb)) <= tolerance))
    return checks


def current():
    return json.loads((OUTPUT/'campaign_state.json').read_text(encoding='utf-8-sig'))


def wait_for_sampling():
    state = current()
    if state['status'] in ('complete', 'complete_seed47_skipped'):
        return
    if state['status'] != 'running':
        raise RuntimeError(f'Unexpected sampling status: {state}')
    worker = psutil.Process(state['pid'])
    if Path(worker.exe()).resolve() != Path(sys.executable).resolve() or SAMPLING_MODULE not in worker.cmdline():
        raise RuntimeError('Sampling process did not match the expected module and executable')
    print(f'Watching sampling PID {worker.pid}', flush=True)
    while state['completed'] < 36:
        if not worker.is_running() or state['status'] != 'running':
            raise RuntimeError(f'Sampling stopped before the seed 44 boundary: {state}')
        time.sleep(.4)
        state = current()
    checks = comparisons(OUTPUT/'seed_comparison.csv')
    skip = all(check['passed'] for check in checks)
    save(OUTPUT/'seed47_decision.json', dict(decision='skip' if skip else 'run',
         criterion='Absolute score gap and gap in sampling effect must both be within tolerance in all six configurations.',
         comparisons=checks))
    print(f'Seed 47 decision: {"skip" if skip else "run"}', flush=True)
    if skip and state['status'] == 'running' and state['completed'] == 36:
        if state['pid'] != worker.pid or SAMPLING_MODULE not in worker.cmdline():
            raise RuntimeError('Sampling process changed before the seed boundary')
        worker.terminate()
        worker.wait(timeout=10)
        state = current()
        if state['completed'] != 36:
            raise RuntimeError(f'A cell from seed 47 had already completed: {state}')
        state.update(status='complete_seed47_skipped', total=36, current=None, seed47_decision='skip')
        save(OUTPUT/'campaign_state.json', state)
        return
    while current()['status'] == 'running' and worker.is_running():
        time.sleep(3)
    if current()['status'] != 'complete':
        raise RuntimeError(f'Sampling stopped unexpectedly: {current()}')
    if worker.is_running():
        worker.wait(timeout=15)


def main():
    wait_for_sampling()
    print('Starting the 20-bin and 40-bin context pilot', flush=True)
    with (OUTPUT/'context_pilot_stdout.log').open('a', encoding='utf-8') as out, (
        OUTPUT/'context_pilot_stderr.log').open('a', encoding='utf-8') as err:
        subprocess.run([sys.executable, '-u', '-m', CONTEXT_MODULE], cwd=ROOT, stdout=out, stderr=err, check=True)


if __name__ == '__main__':
    main()
