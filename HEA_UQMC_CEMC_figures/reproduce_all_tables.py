from pathlib import Path
import subprocess
import sys

for tag in ('1', 'S10', 'S12'):
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / f'Table_{tag}' / 'reproduce.py')], check=True)
