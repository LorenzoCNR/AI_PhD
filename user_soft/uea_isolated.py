"""Continue the frozen UEA campaign with one fresh Python/CUDA process per missing fit."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

from user_soft.uea_data import sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def folder_for(root, tag, job):
    dataset, architecture, seed, arm = job
    return root / 'fits' / tag / dataset / architecture / arm / f'seed_{seed}'


def validate(folder, job, protocol):
    manifest = read(folder / 'manifest.json')
    config = manifest['config']
    if (job != tuple(config[k] for k in ('dataset', 'architecture', 'seed', 'arm'))
            or any(config[k] != v for k, v in protocol.items())
            or manifest['diagnostic'][-1]['step'] != protocol['updates']
            or sha256(folder / 'checkpoint.pt') != manifest['checkpoint_sha256']):
        raise ValueError(f'Cannot reuse incomplete or changed fit at {folder}')
    return manifest


def job_worker(root, frozen, job):
    import torch

    from user_soft import uea_benchmark as benchmark

    torch.set_num_threads(2)
    dataset, arch, seed, arm = job
    data = benchmark.PreparedDataset(dataset, root, torch.device('cuda:0'))
    if data.archive_sha256 != frozen['benchmark_data'][dataset]['archive_sha256']:
        raise ValueError(f'Changed archive for {dataset}')
    benchmark.train_job(data, arch, arm, seed, frozen['protocol'], root, frozen['tag'], pilot=False)


def continue_campaign(root, frozen):
    from user_soft.rat_runner import atomic_json
    from user_soft.uea_report import write_csv

    plan = list(product(frozen['datasets'], frozen['architectures'], frozen['seeds'], frozen['objectives']))
    if any(sha256(path) != digest for path, digest in frozen['source_hashes'].items()):
        raise ValueError('Frozen encoder, loss or runner sources have changed')
    handoff = read(root / 'handoff.json')
    cutoff = handoff['completed_after_active']
    marker = root / handoff['marker']
    expected = folder_for(root, frozen['tag'], plan[cutoff])
    if marker != expected or handoff['tag'] != frozen['tag']:
        raise ValueError('Handoff marker disagrees with frozen fit order')
    for job in plan[:cutoff]:
        validate(folder_for(root, frozen['tag'], job), job, frozen['protocol'])
    if marker.is_file():
        if marker.read_text(encoding='utf-8') != handoff['marker_content']:
            raise ValueError('Unexpected handoff marker contents')
        marker.unlink()

    state = root / 'campaign_state.json'
    for index, job in enumerate(plan[cutoff:], cutoff):
        folder = folder_for(root, frozen['tag'], job)
        if not (folder / 'manifest.json').exists():
            atomic_json(state, dict(phase='training_isolated', completed=index, total=len(plan),
                                    current=list(job), tag=frozen['tag']))
            dataset, arch, seed, arm = job
            subprocess.run([sys.executable, '-u', '-m', 'user_soft.uea_isolated', '--root', str(root),
                            '--job', dataset, arch, str(seed), arm], check=True)
        validate(folder, job, frozen['protocol'])

    reference = ('PEMS-SF', 'transformer', 42, 'soft')
    pilot = validate(folder_for(root, frozen['tag'], reference), reference, frozen['protocol'])
    timing = []
    for index, job in enumerate(plan):
        name, arch, seed, arm = job
        if (name, arch) != reference[:2]:
            continue
        result = validate(folder_for(root, frozen['tag'], job), job, frozen['protocol'])
        worker = 'pilot' if job == reference else 'shared_process' if index < cutoff else 'fresh_process'
        timing.append(dict(dataset=name, architecture=arch, seed=seed, arm=arm, worker=worker,
                           seconds=result['training_seconds'], peak_mib=result['peak_bytes']/2**20,
                           ratio_to_soft_pilot=result['training_seconds']/pilot['training_seconds']))
    write_csv(root / 'worker_timing.csv', timing)
    atomic_json(state, dict(phase='awaiting_validation_review', completed=len(plan), total=len(plan),
                            tag=frozen['tag']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/ai_time_series_benchmarks'))
    parser.add_argument('--job', nargs=4)
    args = parser.parse_args()
    root = args.root.resolve()
    frozen = read(root / 'campaign_manifest.json')
    if args.job is None:
        continue_campaign(root, frozen)
    else:
        name, arch, seed, arm = args.job
        job_worker(root, frozen, (name, arch, int(seed), arm))


if __name__ == '__main__':
    main()
