"""M7 B3 unit 6: `scripts/21_replay_check.py` replays E1's answers against X1's table."""

import importlib.util
import json
import socket
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("replay_check", ROOT / "scripts/21_replay_check.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
MODEL_FILE = ROOT / "results/distilbert_varied_predictions_val_scaled.csv"
E1_FILE = ROOT / "results/m7_llm_backup_val.csv"
X1_FILE = ROOT / "results/m7_cutoff.json"

pytestmark = pytest.mark.skipif(
    not (MODEL_FILE.exists() and E1_FILE.exists() and X1_FILE.exists()),
    reason="saved val files missing",
)


def copy_inputs(tmp_path):
    dest = tmp_path / "results"
    dest.mkdir()
    for path in (MODEL_FILE, E1_FILE, X1_FILE):
        (dest / path.name).write_bytes(path.read_bytes())
    return tmp_path


def test_real_files_pass_and_print_the_six_lines(capsys):
    assert cli.main([]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "model answers: saved file, the service was not asked",
        "model only: 280 of 280 give the saved model intent",
        "LLM only: 280 of 280 end where E1's saved answer says",
        "hybrid at 0.9: 280 of 280 take the path of X1's table",
        "hybrid totals against X1's row: in-list right 225 (225), in-list sent 74 (74), "
        "off-list sent 36 (36), off-list caught 36 (36)",
        "saved LLM answers only: no LLM call, no cost",
    ]


def test_a_kept_message_moved_below_the_cutoff_fails(tmp_path, capsys):
    root = copy_inputs(tmp_path)
    model_path = root / "results" / MODEL_FILE.name
    model = pd.read_csv(model_path, keep_default_na=False)
    row = next(
        i
        for i, (confidence, gold) in enumerate(zip(model["confidence"], model["gold"], strict=True))
        if float(confidence) >= 0.90 and gold
    )
    model.loc[row, "confidence"] = 0.30
    model.to_csv(model_path, index=False)
    assert cli.main(["--root", str(root)]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_a_different_chosen_cutoff_fails(tmp_path, capsys):
    root = copy_inputs(tmp_path)
    cutoff_path = root / "results" / X1_FILE.name
    saved = json.loads(cutoff_path.read_text())
    saved["chosen"] = 0.85
    cutoff_path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    assert cli.main(["--root", str(root)]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_an_e1_file_without_its_last_row_is_refused(tmp_path, capsys):
    root = copy_inputs(tmp_path)
    e1_path = root / "results" / E1_FILE.name
    lines = e1_path.read_text().splitlines()
    e1_path.write_text("\n".join(lines[:-1]) + "\n")
    assert cli.main(["--root", str(root)]) == 1
    assert "different messages" in capsys.readouterr().out


def test_a_dead_service_fails_and_model_only_is_zero_of_280(capsys):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    assert cli.main(["--service-url", url]) == 1
    out = capsys.readouterr().out
    assert f"model answers: live from {url}" in out
    assert "model only: 0 of 280" in out
    assert "MISMATCH" in out
