# This conftest ensures the package can be imported despite spaces in the root directory.
import sys
from pathlib import Path

# Add the project root (two levels up) to sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
