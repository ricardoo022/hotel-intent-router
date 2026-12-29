"""M7 X2 tasks 1-2: frozen settings, setup order, records, preflight, run (no paid call)."""

import dataclasses
import hashlib
import json
import re
from contextlib import nullcontext

import pandas as pd
import pytest

from hotel_router import hybrid_run as hr
from hotel_router.llm_backup import message_id
from hotel_router.router_actions import NONE_ANSWER, RECEPTION, ROOT
from hotel_router.router_clients import MAX_OUTPUT_TOKENS, HttpModelClient
from hotel_router.router_graph import HYBRID_CUTOFF, RECORD_FIELDS, Router
from hotel_router.router_replay import SavedLlm, SavedModel, load_e1, load_saved_model

ONNX = ROOT / "models" / "onnx" / "distilbert_varied_seed42.onnx"


def _json(path):
    return json.loads((ROOT / path).read_text())


def test_setup_order_is_a_balanced_williams_square():
    a, b, c, d = hr.SETUPS
    orders = [hr.setup_order(i) for i in range(4)]
    assert orders == [(a, b, d, c), (b, c, a, d), (c, d, b, a), (d, a, c, b)]
    assert hr.setup_order(4) == orders[0] and hr.setup_order(7) == orders[3]
    assert all(sorted(place) == sorted(hr.SETUPS) for place in zip(*orders, strict=True))
    pairs = [(o[k], o[k + 1]) for o in orders for k in range(3)]
    assert sorted(pairs) == sorted((x, y) for x in hr.SETUPS for y in hr.SETUPS if x != y)


def test_settings_for_each_setup():
    frozen = hr.load_frozen()
    none, m4, llm, hyb = (hr.settings_for(s, frozen) for s in hr.SETUPS)
    assert (none.mode, none.threshold) == ("model_only", None)
    assert (m4.mode, m4.threshold) == ("model_only", 0.439642)
    assert llm.mode == "llm_only"
    assert (hyb.mode, hyb.cutoff) == ("hybrid", 0.90)
    assert none.max_llm_tries is None and m4.max_llm_tries is None
    assert llm.max_llm_tries == 375 and hyb.max_llm_tries == 375
    with pytest.raises(ValueError):
        hr.settings_for("nope", frozen)


def test_frozen_file_values_match_their_sources():
    frozen = json.loads(hr.FROZEN_PATH.read_text())
    assert frozen["m4_threshold"] == _json("results/m4_thresholds.json")["distilbert"]["threshold"]
    assert frozen["hybrid_cutoff"] == _json("results/m7_cutoff.json")["chosen"] == HYBRID_CUTOFF
    assert frozen["onnx_sha256"] == _json("results/m5_export_check.json")["onnx_sha256"]
    for name in ("prompt", "messages"):
        digest = hashlib.sha256((ROOT / frozen[f"{name}_path"]).read_bytes()).hexdigest()
        assert frozen[f"{name}_sha256"] == digest
    assert frozen["setups"] == list(hr.SETUPS) and "scoring_sha256" not in frozen
    assert frozen["order_rule"] == "Williams 4x4 by message index"
    app = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in frozen["app_sha256"]}
    assert len(app) == 6 and app == frozen["app_sha256"]
    source = (ROOT / "scripts" / "07_llm_router.py").read_text()
    assert not frozen["messages_path"].startswith("/")
    assert frozen["llm_model"] == re.search(r'^MODEL = "([^"]+)"', source, re.M).group(1)
    assert frozen["temperature"] == int(re.search(r"^TEMPERATURE = (\d+)", source, re.M).group(1))
    assert frozen["max_output_tokens"] == MAX_OUTPUT_TOKENS


def test_load_frozen_refuses_a_missing_key(tmp_path):
    data = json.loads(hr.FROZEN_PATH.read_text())
    del data["m4_threshold"]
    (tmp_path / "frozen.json").write_text(json.dumps(data))
    assert issubclass(hr.Refused, ValueError)
    with pytest.raises(hr.Refused, match="m4_threshold"):
        hr.load_frozen(tmp_path / "frozen.json")


@pytest.fixture(scope="module")
def saved():
    model = load_saved_model(ROOT / "results/distilbert_varied_predictions_val_scaled.csv")
    return model, load_e1(ROOT / "results/m7_llm_backup_val.csv", model)


@pytest.fixture(scope="module")
def messages(saved):
    model, _ = saved
    keep = pd.concat([model[model["gold"] != ""].head(6), model[model["gold"] == ""].head(2)])
    keep = keep.sort_index()
    gold = keep["gold"].to_numpy()
    return pd.DataFrame(
        {
            "text": keep["text"].to_numpy(),
            "intent": gold,
            "off_list_kind": ["val" * (g == "") for g in gold],
        }
    )


def routers(saved, model_client=None, limits=None):
    model, e1 = saved
    out = {}
    for setup in hr.SETUPS:
        settings = hr.settings_for(setup, hr.load_frozen())
        if setup in (limits or {}):
            settings = dataclasses.replace(settings, max_llm_tries=int(limits[setup]))
        out[setup] = Router(settings, model_client or SavedModel(model), SavedLlm(e1))
    return out


@pytest.fixture(scope="module")
def full_csv(saved, messages, tmp_path_factory):
    path = tmp_path_factory.mktemp("full") / "records.csv"
    assert hr.run(messages, routers(saved), path) == ""
    return path.read_text().splitlines(keepends=True)


@pytest.fixture
def saved_file(full_csv, tmp_path):
    def make(lines=None):  # the first `lines` lines of the full run (all when None)
        (tmp_path / "records.csv").write_text("".join(full_csv[:lines]))
        return tmp_path / "records.csv"

    return make


def test_run_writes_four_records_per_message_in_the_williams_order(saved_file, messages):
    records = hr.load_records(saved_file())
    assert list(records.columns) == list(hr.RECORD_COLUMNS)
    assert hr.RECORD_COLUMNS[5:] == RECORD_FIELDS
    assert len(records) == 32
    got = zip(
        records.setup, records.id, records.gold, records.off_list_kind, records.turn, strict=True
    )
    for k, fields in enumerate(got):
        i, t = divmod(k, 4)
        text, gold, kind = (messages[c][i] for c in ("text", "intent", "off_list_kind"))
        assert fields == (hr.setup_order(i)[t], message_id(text), gold, kind, str(t + 1))
    hybrid = records[(records["setup"] == "hybrid") & (records["llm_status"] == "ok")]
    assert not hybrid.empty and hybrid["path"].str.contains(">").all()


def test_run_records_match_the_saved_answers(saved, messages, saved_file):
    model, e1 = saved
    pred = model.set_index("text")[["predicted", "confidence"]]
    answer = e1.set_index("text")["predicted"]
    for k, row in hr.load_records(saved_file()).iterrows():
        text = messages["text"][k // 4]
        intent, conf = pred.loc[text]
        llm_end = RECEPTION if answer[text] in ("", NONE_ANSWER) else answer[text]
        want = {"model_only_none": intent, "llm_only": llm_end}
        want["hybrid"] = intent if conf >= 0.90 else llm_end
        assert row["ended_at"] == want.get(row["setup"], row["ended_at"])


def test_run_resumes_at_the_first_missing_pair(saved, messages, saved_file):
    path = saved_file(14)  # header + 13 rows
    assert hr.run(messages, routers(saved), path) == ""
    resumed = path.read_text().splitlines(keepends=True)
    assert len(resumed) == 33 and resumed[:14] == saved_file().read_text().splitlines(True)[:14]
    assert list(hr.load_records(path)["id"]) == [
        message_id(messages["text"][k // 4]) for k in range(32)
    ]


def test_resume_gives_each_llm_setup_its_own_saved_tries(saved, messages, saved_file):
    path, llm = saved_file(14), ["llm_only", "hybrid"]
    done = hr.load_records(path)
    own = done["llm_tries"].astype(int).groupby(done["setup"]).sum()[llm]
    assert own.nunique() == 2
    router_set = routers(saved, limits=own.to_dict())
    while len(hr.load_records(path)) < 4 * len(messages):
        hr.run(messages, router_set, path)
    assert {s: router_set[s].llm_tries_used for s in llm} == own.to_dict()
    asked = hr.load_records(path).iloc[13:].query("llm_status != ''")
    assert set(asked["setup"]) == set(llm) and set(asked["llm_status"]) == {"limit"}
    assert set(asked["reception_reason"]) == {"llm_call_limit"}


def test_a_failed_save_keeps_the_old_file(saved, messages, saved_file, tmp_path):
    folder = tmp_path / "locked"
    folder.mkdir()
    path = folder / "records.csv"
    path.write_text(saved_file(14).read_text())
    before = path.read_bytes()
    folder.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            hr.run(messages, routers(saved), path)
        assert path.read_bytes() == before
        assert [p.name for p in folder.iterdir()] == ["records.csv"]
    finally:
        folder.chmod(0o700)


def test_check_records_refuses_another_order_or_id(saved, messages, saved_file):
    full = saved_file()
    with pytest.raises(hr.Refused, match="already complete"):
        hr.run(messages, routers(saved), full)
    records = hr.load_records(full)
    hr.check_records(records, messages)
    swapped = records.copy()
    swapped.loc[[0, 1], "setup"] = swapped.loc[[1, 0], "setup"].to_numpy()
    with pytest.raises(hr.Refused, match="row 0"):
        hr.check_records(swapped, messages)
    wrong = records.copy()
    wrong.loc[5, "id"] = "000000000000"
    with pytest.raises(hr.Refused, match="row 5"):
        hr.check_records(wrong, messages)
    with pytest.raises(hr.Refused, match="row 1"):
        hr.check_records(records.assign(turn="1"), messages)


def test_technical_stop_reasons():
    base = {f: "" for f in RECORD_FIELDS}
    base |= {"path": "ask_model>act", "model_intent": "book_hotel", "llm_status": ""}
    outage = {"model_intent": "", "reception_reason": "service_unavailable"}
    down = base | outage | {"path": "ask_model>reception"}
    assert hr.technical_stop(down) is not None
    hybrid = down | {"path": "ask_model>check_input>reception", "reception_reason": "invalid_input"}
    assert hr.technical_stop(hybrid) is not None
    quiet = (base, down | {"reception_reason": "invalid_input"}, base | {"llm_status": "invalid"})
    assert all(hr.technical_stop(record) is None for record in quiet)
    for status in ("failed", "limit"):
        assert hr.technical_stop(base | {"llm_status": status}) is not None


def test_run_stops_after_a_service_outage_with_the_record_saved(
    saved, messages, tmp_path, closed_url
):
    path = tmp_path / "records.csv"
    result = hr.run(messages, routers(saved, HttpModelClient(closed_url)), path)
    assert result.startswith("stopped at message 1 of 8, model_only_none")
    records = hr.load_records(path)
    assert len(records) == 1
    assert records.iloc[0]["ended_at"] == RECEPTION


def _preflight(model_client, saved, frozen=None, **paths):
    frozen = frozen or hr.load_frozen()
    paths = {k: ROOT / frozen[f"{k}_path"] for k in ("messages", "prompt")} | paths
    return hr.preflight(frozen, paths["messages"], paths["prompt"], ONNX, model_client, saved[0])


def test_preflight_passes_on_the_real_service(real_service_url, saved):
    _preflight(HttpModelClient(real_service_url), saved)


@pytest.mark.parametrize("which,tail", [("messages", b"\n"), ("prompt", b" ")])
def test_preflight_refuses_a_changed_file(saved, tmp_path, which, tail, closed_url):
    copy = tmp_path / which
    copy.write_bytes((ROOT / hr.load_frozen()[f"{which}_path"]).read_bytes() + tail)
    with pytest.raises(hr.Refused, match=f"{which}_sha256"):
        _preflight(HttpModelClient(closed_url), saved, **{which: copy})


def test_preflight_refuses_a_closed_port(saved, closed_url, onnx_file):
    with pytest.raises(hr.Refused, match="service does not match the saved model"):
        _preflight(HttpModelClient(closed_url), saved)


def test_preflight_warm_up_bound_is_1e_minus_4(saved, onnx_file):
    for shift, ok in ((5e-5, True), (1e-3, False)):
        rows = saved[0].copy()
        rows.loc[rows.index[0], "confidence"] += shift
        with nullcontext() if ok else pytest.raises(hr.Refused, match="service does not match"):
            _preflight(SavedModel(saved[0]), (rows,))


def test_preflight_refuses_a_changed_app_file(saved, closed_url, onnx_file):
    frozen = hr.load_frozen()
    name = "src/hotel_router/router_graph.py"
    frozen["app_sha256"][name] = "0" * 64
    with pytest.raises(hr.Refused, match=name):
        _preflight(HttpModelClient(closed_url), saved, frozen=frozen)
