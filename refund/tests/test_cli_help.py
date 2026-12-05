"""Verify all runner CLIs support --help and helper modules import without tau-bench or cloud credentials."""
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REFUND_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", [
    "run_refund.py",
    "attribution_judge.py",
    "replay_carryover.py",
    "stageb_grid.py",
    "comovement_grid.py",
])
def test_runner_help_without_tau_or_credentials(script):
    res = subprocess.run(
        [sys.executable, str(REFUND_DIR / script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{script} --help failed:\n{res.stderr}"
    assert "usage:" in res.stdout.lower()


def test_helper_modules_import_cleanly():
    if str(REFUND_DIR) not in sys.path:
        sys.path.insert(0, str(REFUND_DIR))
    re_mod = importlib.import_module("replay_edits")
    ro_mod = importlib.import_module("request_origin")
    assert callable(re_mod.r2) and callable(re_mod.r5)
    assert callable(ro_mod.msg_asks_non_orig) and callable(ro_mod.first_unauth_return_idx)
