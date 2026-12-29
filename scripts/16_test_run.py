"""M4 E1: the single test run. Never prints a message.

`local` scores DistilBERT (seeds 42-46) and the baseline on the test files, once.
`rehearse` runs the same scoring on validation, writes nothing and never opens a test file.
`llm` sends the in-list synthetic test messages to the frozen LLM; a rerun after a crash
pays only for the rows missing from the journal.

Usage: uv run python scripts/16_test_run.py rehearse --model-root PATH --results-dir results
       uv run python scripts/16_test_run.py local --model-root PATH --raw PATH
       uv run --env-file .env python scripts/16_test_run.py llm     (paid)
"""

import argparse
import importlib.util
import os
import time
import urllib.request
from pathlib import Path

from hotel_router import testrun
from hotel_router.distilbert import load_config

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data/processed"
CONFIG = ROOT / "configs/distilbert_b1.json"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compute_logits = _load("calibrate", "14_calibrate.py").compute_logits
router = _load("llm_router", "07_llm_router.py")


def _logits_of(model_dir: Path, texts: list[str]):
    return compute_logits(model_dir, texts, load_config(CONFIG))


def _local(a) -> None:
    record = testrun.run_local(
        a.model_root, a.raw, a.processed_dir, a.results_dir, a.out_dir, ROOT, _logits_of
    )
    print(f"rows {record['rows']}")
    print(f"near a new training row {record['near']}")
    print(f"wrote 4 files to {a.out_dir}")


def _rehearse(a) -> None:
    model_dir = a.model_root / "distilbert_varied_seed42"
    result = testrun.rehearse(model_dir, PROCESSED_DIR, a.results_dir, _logits_of)
    print(
        f"rehearsal ok: DistilBERT {result['distilbert_rows']} rows and baseline "
        f"{result['baseline_rows']} rows repeat the committed validation predictions"
    )


def _llm(a) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key or any(c.isspace() or not c.isprintable() for c in api_key):
        raise testrun.Refused("OPENROUTER_API_KEY is missing or malformed; no call was made")
    meta = testrun.run_llm(a.processed_dir, a.out_dir, api_key, router, a.opener, a.sleep)
    print(
        f"invalid answers {len(meta['invalid_rows'])}, "
        f"off-list rows not sent {meta['off_list_rows_not_sent']}"
    )
    print(f"wrote {a.out_dir / testrun.LLM_FILE}")


def main(argv: list[str] | None = None, opener=urllib.request.urlopen, sleep=time.sleep) -> int:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = args.add_subparsers(dest="command", required=True)
    local = commands.add_parser("local")
    local.add_argument("--model-root", type=Path, required=True)
    local.add_argument("--raw", type=Path, required=True)
    local.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    local.add_argument("--results-dir", type=Path, default=ROOT / "results")
    local.add_argument("--out-dir", type=Path, default=ROOT / "results")
    local.set_defaults(run=_local)
    rehearse = commands.add_parser("rehearse")
    rehearse.add_argument("--model-root", type=Path, required=True)
    rehearse.add_argument("--results-dir", type=Path, required=True)
    rehearse.set_defaults(run=_rehearse)
    llm = commands.add_parser("llm")
    llm.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    llm.add_argument("--out-dir", type=Path, default=ROOT / "results")
    llm.set_defaults(run=_llm, opener=opener, sleep=sleep)
    a = args.parse_args(argv)

    try:
        a.run(a)
    except testrun.Refused as error:
        print(error)
        return 1
    except Exception as error:
        # No traceback and no message: a library's error can quote a test message.
        where = f" on {error.filename}" if isinstance(error, OSError) and error.filename else ""
        print(f"{a.command} failed ({type(error).__name__}){where}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
