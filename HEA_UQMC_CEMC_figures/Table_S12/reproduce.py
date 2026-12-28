from pathlib import Path
import sys

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent/'analysis'))
from tables import run

if __name__ == '__main__':
    run(folder)
