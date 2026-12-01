"""Repeat active-monkey held-out Time fits with a 100 ms positive lag."""
from filelock import FileLock
import torch

from user_soft.monkey_data import load_train_validation
from user_soft.rat_runner import atomic_json
from . import run_monkey_heldout_cebra as cebra_runner
from . import run_monkey_time_sampling_pilot as soft_runner
from .prepare_data import PROJECT
from .run_time_soft import TimeSoftSampler


TIME_OFFSET = 100
OUTPUT = soft_runner.OUTPUT / 'heldout_sampling_time_lag_100ms_seed_42'


def train():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / 'train.lock'), timeout=0):
        rows = load_train_validation(PROJECT, 'active')['train']
        data = soft_runner.prepared(rows)
        sampler = TimeSoftSampler(data['time_id'], data['trial_id'], time_offset=TIME_OFFSET)
        smoke = soft_runner.smoke(data, sampler, time_offset=TIME_OFFSET)
        atomic_json(OUTPUT / 'soft_smoke.json', smoke)
        print('Soft smoke passed', smoke, flush=True)
        cebra_smoke = cebra_runner.fit('cebra_time', rows, OUTPUT / 'smoke' / 'cebra_time', 3,
                                       time_offset=TIME_OFFSET)
        assert cebra_smoke['eligible_anchors'] == len(sampler.eligible)
        cebra_runner.fit('cebra_time', rows, OUTPUT / 'cebra_time', soft_runner.STEPS,
                         time_offset=TIME_OFFSET)
        soft_runner.fit('sampled', data, sampler, rows.provenance['source_sha256'], time_offset=TIME_OFFSET,
                        output_root=OUTPUT)


if __name__ == '__main__':
    train()
