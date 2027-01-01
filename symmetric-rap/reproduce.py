"""Run from any directory. The detailed CSV outputs in the extracted copy will be regenerated."""
from pathlib import Path
import sys,subprocess
root=Path(__file__).resolve().parent
jobs=['pilot/pilot.py','run.py small 0 3','tests.py','deploy.py','run.py dev 100 101',
      'run.py main 0 5','run.py extra 0 3','run.py scale 0 2','ablate.py','certificates.py',
      'select_model.py','fullpool.py','confirm.py','verify_full.py','benchmark.py','summarize.py','plot.py','paired.py','crossing.py','bridge.py','check_bridge.py','results_note.py']
for job in jobs[:4] if '--quick' in sys.argv else jobs:
    print('Running',job,flush=True)
    subprocess.run([sys.executable,*job.split()],check=True,cwd=root)
