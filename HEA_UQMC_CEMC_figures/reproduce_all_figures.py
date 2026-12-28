from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for tag in [*range(1, 7), *(f'S{i}' for i in range(6, 22))]:
    subprocess.run([sys.executable, str(root / f'Fig_{tag}' / 'plot.py')], check=True)
