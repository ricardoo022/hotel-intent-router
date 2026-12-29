"""E1: the shared code in src/hotel_router is installed with the project."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_package_imports_from_src():
    import hotel_router

    assert Path(hotel_router.__file__).resolve().parent == REPO_ROOT / "src" / "hotel_router"


def test_scripts_can_import_package():
    # A script runs with scripts/ as its own folder, not the repo root,
    # so the import only works if the package is installed.
    result = subprocess.run(
        [sys.executable, "-c", "import hotel_router"],
        cwd=REPO_ROOT / "scripts",
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
