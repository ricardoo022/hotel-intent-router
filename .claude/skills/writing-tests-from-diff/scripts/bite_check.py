"""Check that a test bites: break one line, run that test, always restore the file.

Usage: bite_check.py FILE LINE REPLACEMENT NODE_ID

  FILE         source file to break (path relative to the current directory)
  LINE         1-based line number to replace
  REPLACEMENT  new content for that line, without indentation (the original
               indentation is kept)
  NODE_ID      one pytest node id, e.g. tests/test_x.py::test_y

The AI picks the line and the replacement; this script does the rest.
Exit code: 0 = BIT (the test failed on broken code, good), 1 = DID NOT BITE
(the test still passed, rewrite it), 2 = could not check (bad line, or the
test already fails or errors without the change).
"""

import os
import signal
import subprocess
import sys
from pathlib import Path


def pytest_exit(node_id):
    return subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", node_id],
        capture_output=True,
        text=True,
    ).returncode


def check(path, line_no, replacement, node_id):
    original = path.read_bytes()
    lines = original.decode().splitlines(keepends=True)
    if not 1 <= line_no <= len(lines):
        print(f"ERROR: {path} has {len(lines)} lines, no line {line_no}")
        return 2
    if pytest_exit(node_id) != 0:
        print(f"ERROR: {node_id} does not pass before the change; fix it first")
        return 2
    old = lines[line_no - 1]
    indent = old[: len(old) - len(old.lstrip())]
    ending = old[len(old.rstrip("\r\n")) :]
    lines[line_no - 1] = indent + replacement + ending
    try:
        path.write_text("".join(lines))
        # Same size + same mtime second would make Python reuse a stale .pyc.
        later = path.stat().st_mtime + 5
        os.utime(path, (later, later))
        code = pytest_exit(node_id)
    finally:
        path.write_bytes(original)
    if code == 1:
        print(f"BIT: {node_id} fails when {path}:{line_no} becomes: {replacement}")
        return 0
    if code == 0:
        print(f"DID NOT BITE: {node_id} still passes when {path}:{line_no} becomes: {replacement}")
        return 1
    print(f"ERROR: pytest exited {code} on the broken code (not a test failure)")
    return 2


def main(argv):
    if len(argv) != 4 or not argv[1].isdigit():
        print(__doc__)
        return 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run the finally block
    return check(Path(argv[0]), int(argv[1]), argv[2], argv[3])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
