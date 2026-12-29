import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from hotel_router import newset as ns
from hotel_router.blindcall import Journal, LimitReached, environment, parse_output
from hotel_router.synthetic import build_reference, load_synthetic

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/bitext/bitext_hospitality.csv"
TRAIN = ROOT / "data/processed/bitext_train.csv"
needs_raw = pytest.mark.skipif(not RAW.exists(), reason="raw Bitext not downloaded")


@needs_raw
def test_blind_rules_and_frozen_set(tmp_path):
    h = lambda s: hashlib.sha256(("42:" + s).encode()).hexdigest()  # noqa: E731
    env = environment(tmp_path, {"a": 1})
    assert set(env) == {"PATH", "TMPDIR", "HOME", "XDG_DATA_HOME", "OPENCODE_CONFIG_CONTENT"}
    assert env["HOME"] == str(tmp_path)
    fix = ROOT / "tests/fixtures/m7_b4"
    assert parse_output((fix / "reply.jsonl").read_text()) == ("ok", 277)
    exc = pytest.raises(LimitReached, parse_output, (fix / "limit_error.jsonl").read_text())
    assert (exc.value.message, exc.value.retry_after_ms) == ("usage limit reached", 60000)
    assert len(ns.TARGETS) == 39 and sum(n for _, n in ns.TARGETS.values()) == 310
    guide = ns.guide_text()
    cases = [("check in", 1), ("cancel", 1), ("pet", 1), ("the guest wants the", 1), ("quiet", 0)]
    assert [bool(ns.situation_problem(t, guide)) for t, _ in cases] == [bool(b) for _, b in cases]
    assert ns.parse_labels('{"1": "check_in", "2": "in_prompt"}', 2) == ["check_in", "in_prompt"]
    sits = pd.read_csv(ns.SITUATIONS, dtype=str, keep_default_na=False)
    assert len(sits) == 310 and sits["situation"].str.lower().nunique() == 310
    assert all(ns.situation_problem(t, guide) is None for t in sits["situation"])
    proof = json.loads((ns.WORK / "blind_proof.json").read_text())["clean"]
    assert proof["tools"] == 0 and proof["work_folder_outside_repo"]
    assert not any(proof[k] for k in ("has_claude_md", "has_skill", "has_repo_path"))
    lines = [json.loads(x) for x in (ns.WORK / "journal.jsonl").read_text().splitlines()]
    assert all(r["model"] == ns.MODEL for r in lines)
    assert all(r["input_tokens"] <= 400 + (len(r["system"]) + len(r["prompt"])) / 2 for r in lines)
    frame = pd.read_csv(ROOT / "data/processed/synthetic_val.csv", dtype=str, keep_default_na=False)
    extra = frame[frame["intent"] == ""].iloc[:10].copy()
    extra["text"] += " extra"
    frame = pd.concat([frame, extra], ignore_index=True)
    off_ids = frame.loc[frame["intent"] == "", "text"].map(ns.message_id)
    order = sorted(off_ids.index, key=lambda i: h(off_ids[i]))
    frame.loc[order[:30], "intent"] = "in_prompt"
    frame.loc[order[30:], "intent"] = "not_in_prompt"
    rows = frame.assign(label=frame["intent"], profile="p01")
    ids = [ns.message_id(t) for t in rows["text"]]
    rows["id"], rows["number"] = ids, range(len(rows))
    rows["rank"] = [h(i) for i in ids]
    kept = ns.choose(rows)
    assert len(kept) == 250 and kept["label"].nunique() == 25
    top7 = sorted(ns.INTENTS)[:7]
    gr = rows.sort_values("rank")
    for name in ns.INTENTS:
        grp = rows[rows["label"] == name].sort_values("rank")
        want = set(grp["id"].iloc[: 10 - (1 + (name in top7))])
        assert set(kept[kept["label"] == name]["id"]) == want
    for g in ns.GROUPS:
        assert set(kept[kept["label"] == g]["id"]) == set(gr[gr["label"] == g]["id"].head(25))
    inside = rows["label"].isin(ns.INTENTS)
    short = rows.copy()
    short.loc[~inside, "label"] = ["in_prompt"] * 40 + ["not_in_prompt"] * 20
    sk = ns.choose(short)
    expect = set(short[short["label"] == "in_prompt"].sort_values("rank")["id"].iloc[:30])
    got = sk[~sk["label"].isin(ns.INTENTS)]["id"]
    assert set(got) == expect | set(short[short["label"] == "not_in_prompt"]["id"])
    with pytest.raises(ValueError):
        ns.choose(pd.concat([rows[inside].iloc[31:], rows[~inside]]))
    meta = json.loads(ns.OUT_META.read_text())
    df = load_synthetic(ns.OUT_CSV)
    assert hashlib.sha256(ns.OUT_CSV.read_bytes()).hexdigest() == meta["hashes"]["csv_sha256"]
    assert len(df) == 250 and (df["intent"] != "").sum() == 200
    kinds = df.loc[df["intent"] == "", "off_list_kind"].value_counts().to_dict()
    assert kinds == {"in_prompt": 25, "not_in_prompt": 25}
    vc = df[df["intent"] != ""]["intent"].value_counts().to_dict()
    assert all(n == vc.get(k, 0) for k, n in meta["counts"]["per_intent"].items())
    pf = meta["counts"]["per_profile"]
    assert len(pf) == 16 and max(pf.values()) <= 25
    assert meta["written_by"] == "AI" and meta["writer_model"] == "opencode-go/deepseek-v4.1-flash"
    ref, others = ns._inputs()
    sit = ns.load_situations()
    msgs, replaced = ns.write_messages(Journal(ns.JOURNAL), sit, ref, others, allow_calls=False)
    intended = [t if ns.TARGETS[t][0] == "in_list" else ns.TARGETS[t][0] for t in sit["target"]]
    rows = msgs.assign(intended=intended, profile=sit["profile"].to_numpy())
    rows["id"] = [ns.message_id(t) for t in rows["text"]]
    labeled, stats = ns.label_messages(Journal(ns.JOURNAL), rows, allow_calls=False)
    assert len(msgs) == 310 and not replaced and not (labeled["label"] == "drop").any()
    assert stats["our_label_vs_intended"] == 287 and stats["opus_vs_intended"] == 303
    assert stats["opus_vs_ours"] == 292 and stats["all_three_agree"] == 286 == 310 - 24
    s = stats["settled"]
    assert sum(s.values()) == 24 and s["not_in_prompt"] == 11 and s["in_prompt"] == 2
    assert s["check_hotel_reservation"] == 5 and s["book_hotel"] == 2
    ones = ("invoices", "host_event", "check_hotel_offers", "cancel_hotel_reservation")
    assert all(s[k] == 1 for k in ones)
    kept = ns.choose(labeled)
    drops = labeled["label"].value_counts().sub(kept["label"].value_counts(), fill_value=0)
    assert len(kept) == 250 and drops["in_prompt"] == 17 and drops["not_in_prompt"] == 12
    assert sum(drops[k] for k in ns.INTENTS) == 31
    a, b = labeled["intended"].isin(ns.INTENTS), labeled["label"]
    assert int((a & b.isin(ns.GROUPS)).sum()) == 4 and int((~a & b.isin(ns.INTENTS)).sum()) == 5


@needs_raw
def test_near_copies():
    ref = build_reference(RAW, TRAIN)
    texts = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)["text"]
    text = next(t for t in texts if len(t) > 60)
    typo = pd.DataFrame({"number": [1], "text": [text[:-1] + ("x" if text[-1] != "x" else "y")]})
    assert ns.near_copies(ref, typo, {}) == {1: "bitext"}
    same = pd.DataFrame({"number": [1, 2], "text": ["zxqv blorpt fizzbuzz quux"] * 2})
    assert ns.near_copies(ref, same, {}) == {2: "new"}
    assert ns.near_copies(ref, same.iloc[:1], {"val.csv": same.iloc[:1]}) == {1: "val.csv"}
