"""Where generated data, downloads, and run outputs live. Override with DSAL_HOME."""

from __future__ import annotations

import os
from pathlib import Path

DATA_HOME = Path(os.environ.get("DSAL_HOME", Path.home() / ".cache" / "ds-agent-lab"))
RUNS_DIR = DATA_HOME / "runs"
