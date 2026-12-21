"""When developing, exercise these sources even if an older distribution is installed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
