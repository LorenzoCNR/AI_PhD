"""Extend the complete temporal Soft protocol to the remaining Figure 1E/ED4 rats."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import torch
from filelock import FileLock

from user_soft.rat_runner import atomic_json, now

from . import run_achilles_time_soft_2d as original


OUTPUT = original.ROOT / 'results/stime_condivise_1e_ext4_2d/sampling_completo'
RATS = ('buddy', 'cicero', 'gatsby')
SCHEDULE = [(seed, rat, mode, arch, method, fold)
            for seed in original.SEEDS for rat in RATS
            for mode, arch, method in original.MODELS for fold in original.FOLDS]


def existing_achilles():
    state = json.loads((original.OUTPUT / 'campaign_state.json').read_text(encoding='utf-8'))
    path = original.OUTPUT / 'heldout_decoding.csv'
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(seed, method, fold) for seed in original.SEEDS
                for _, _, method in original.MODELS for fold in original.FOLDS}
    actual = {(int(row['seed']), row['method'], int(row['fold'])) for row in rows
              if row['rat'] == 'achilles'}
    if state['status'] != 'complete' or state['completed'] != len(expected) or len(rows) != len(expected) or actual != expected:
        raise ValueError(f'Incomplete Achilles campaign: {path}')
    return rows


def run_worker(index):
    seed, rat, mode, arch, method, fold = SCHEDULE[index]
    torch.set_num_threads(2)
    prepared, _ = original.prepare_folds(rat)
    original.run_cell(prepared[fold], seed, fold, mode, arch, method, rat=rat, output=OUTPUT / rat)
    print(f'CUDA peak: allocated={torch.cuda.max_memory_allocated(original.DEVICE) / 2**20:.0f} MiB, '
          f'reserved={torch.cuda.max_memory_reserved(original.DEVICE) / 2**20:.0f} MiB', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=int, choices=range(len(SCHEDULE)), metavar='INDEX')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('The complete-sampling campaign requires CUDA')
    if args.worker is not None:
        run_worker(args.worker)
        return
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / 'campaign.lock', timeout=0):
        state_path = OUTPUT / 'campaign_state.json'
        state = dict(status='preflight', pid=os.getpid(), total=len(SCHEDULE),
                     completed=0, achilles_reused=0, current=None, started=now())
        atomic_json(state_path, state)
        try:
            achilles = existing_achilles()
            reference_hashes = {}
            for rat in RATS:
                prepared, hashes = original.prepare_folds(rat)
                del prepared
                reference_hashes.update(hashes)
                print(f'{rat}: official train/valid/test support verified for all three folds', flush=True)
            reference_manifest = original.OUTPUT / 'campaign_manifest.json'
            manifest = dict(
                achilles_campaign_manifest=str(reference_manifest.relative_to(original.ROOT)),
                achilles_campaign_sha256=original.sha256(reference_manifest),
                achilles_reused=len(achilles), rats=RATS, schedule=SCHEDULE,
                reference_sha256=reference_hashes,
                dataset_scope='official trial-disjoint TRAIN, VALID and TEST folds',
                sampling='complete candidate union', device='cuda:0',
                decoder='same Figure 2D cosine kNN as the Achilles complete campaign')
            # Use JSON-native arrays so the manifest is identical on resume.
            manifest = json.loads(json.dumps(manifest))
            manifest_path = OUTPUT / 'campaign_manifest.json'
            if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
                raise ValueError('Campaign schedule or data provenance changed')
            atomic_json(manifest_path, manifest)
            state.update(status='running', achilles_reused=len(achilles))
            rows = []
            for seed, rat, mode, arch, method, fold in SCHEDULE:
                state.update(current=dict(rat=rat, seed=seed, fold=fold, mode=mode, architecture=arch),
                             worker_pid=None, updated=now())
                atomic_json(state_path, state)
                cell = original.cell_directory(OUTPUT / rat, seed, fold, mode, arch)
                reused = (cell / 'decoding.json').is_file()
                if not reused:
                    print(f'START {len(rows)+1}/{len(SCHEDULE)} {rat} seed={seed} {method} fold={fold}', flush=True)
                started = time.perf_counter()
                if not reused:
                    command = [sys.executable, '-u', '-m', __spec__.name, '--worker', str(len(rows))]
                    with subprocess.Popen(command, cwd=original.ROOT, stdout=sys.stdout, stderr=sys.stderr,
                                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as worker:
                        state.update(worker_pid=worker.pid, updated=now())
                        atomic_json(state_path, state)
                        if worker.wait() != 0:
                            raise RuntimeError(f'Fit worker failed: {rat} seed={seed} {method} fold={fold}')
                row = original.read_completed_cell(cell)
                rows.append(row)
                original.write_csv(OUTPUT / 'heldout_decoding.csv', achilles + rows)
                state.update(completed=len(rows), worker_pid=None, updated=now())
                atomic_json(state_path, state)
                label = 'REUSED' if reused else 'COMPLETE'
                print(f'{label} {len(rows)}/{len(SCHEDULE)} {rat} seed={seed} {method} fold={fold} '
                      f'wall={time.perf_counter()-started:.1f}s', flush=True)
            state.update(status='complete', current=None)
        except BaseException as error:
            state.update(status='failed', worker_pid=None, error=repr(error))
            raise
        finally:
            atomic_json(state_path, dict(state, updated=now()))


if __name__ == '__main__':
    main()
