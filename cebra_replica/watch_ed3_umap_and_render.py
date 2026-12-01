"""Watch the three requested UMAP processes and render their figures on success."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/figura_1/fig1d_ext3/stime_condivise/umap/log'
MANIFOLDS = ROOT / 'results/rat_paper_replication_2023_v1/ED3/manifold/umap'
RENDER = ROOT / 'cebra_replica/rat_fig1d_ed3_five_reference_and_achilles_soft.py'
PIDS_PATH = OUT / 'umap_processes.json'


def save(state):
    path = OUT/'umap_figure_state.json'
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(state, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pids = json.loads(PIDS_PATH.read_text(encoding='utf-8-sig'))
    state = {'status': 'running', 'pid': os.getpid(), 'rats': {
        rat: {'status': 'waiting', 'pid': pid} for rat, pid in pids.items()}}
    while True:
        pending = False
        for rat, pid in pids.items():
            row = state['rats'][rat]
            if row['status'] in ('complete', 'failed'):
                continue
            folder = MANIFOLDS/rat/'window10_flat/seed_42'
            manifest = folder/'manifest.json'
            if manifest.exists():
                row['status'] = 'rendering'
                save(state)
                with (OUT/f'{rat}_render.log').open('w', encoding='utf-8') as log:
                    result = subprocess.run([sys.executable, str(RENDER), '--paper', rat],
                                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                row['status'] = 'complete' if result.returncode == 0 else 'failed'
                row['render_exit_code'] = result.returncode
            else:
                try:
                    proc = psutil.Process(pid)
                    if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                        raise psutil.NoSuchProcess(pid)
                    times = proc.cpu_times()
                    row.update(status='running', elapsed_seconds=round(time.time()-proc.create_time()),
                               cpu_user_seconds=round(times.user, 1), cpu_system_seconds=round(times.system, 1),
                               ram_mb=round(proc.memory_info().rss/2**20),
                               stdout_bytes=(OUT/f'{rat}_stdout.log').stat().st_size)
                    pending = True
                except (psutil.Error, OSError):
                    row.update(status='failed', error='Process ended without a completed embedding manifest')
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        state['status'] = ('running' if pending else
                           'complete' if all(r['status']=='complete' for r in state['rats'].values()) else 'partial')
        save(state)
        print(json.dumps(state, ensure_ascii=False), flush=True)
        if not pending:
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
