"""Runner wrapper for generating NetraAI model health & audit outputs."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from diagnostics.model_health_audit import main as run_audit


if __name__ == "__main__":
    raise SystemExit(run_audit())
