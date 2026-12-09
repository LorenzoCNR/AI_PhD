"""Finish the cached TRAIN/VALID analysis as saved fits become available."""
import os
import subprocess
import sys
import time

import psutil

from .run_preflight import OUT, ROOT, load_json
from user_soft.rat_runner import atomic_json

def invoke(script,*args):
    subprocess.run([sys.executable, '-u', '-m', f'{__package__}.{script}', *args], check=True, cwd=ROOT,env=os.environ.copy())

def main():
    seen=None
    while True:
        state=load_json(OUT/'TRAINING_STATE.json')
        count=state['completed']
        if count!=seen or state['status']=='complete':
            invoke('analyze_preflight','temporal')
            if seen is None or count%8==0 or state['status']=='complete':
                invoke('render_preflight')
            seen=count
        if state['status']=='complete':
            manifest=load_json(OUT/'MANIFEST.json')
            assert manifest['status']=='complete' and manifest['new_fits_analyzed']==24
            atomic_json(OUT/'ANALYSIS_STATE.json',dict(status='complete',new_fits_analyzed=24))
            return
        if not psutil.pid_exists(state['pid']):
            invoke('render_preflight')
            raise RuntimeError(f'Training process ended at {count}/24')
        atomic_json(OUT/'ANALYSIS_STATE.json',dict(status='monitoring',training_fits_complete=count))
        time.sleep(45)

if __name__=='__main__':
    try:
        main()
    except Exception as error:
        atomic_json(OUT/'ANALYSIS_STATE.json',dict(status='failed',error=repr(error)))
        raise
