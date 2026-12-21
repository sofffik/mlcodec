"""Allow a source-only run from the full codec checkout, without installing either wheel."""
import importlib.util
from pathlib import Path
import sys

if importlib.util.find_spec("mlcodec_versions") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
