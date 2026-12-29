import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from hotel_router.blindcall import MODEL, Journal
from hotel_router.labels import INTENTS
from hotel_router.llm_backup import message_id
from hotel_router.synthetic import build_reference, check_against_bitext, similar_pairs

ROOT = Path(__file__).resolve().parents[2]
PROC, WORK, CONFIG = ROOT / "data/processed", ROOT / "data/m7_b4", ROOT / "configs/m7_b4"
JOURNAL, SITUATIONS = WORK / "journal.jsonl", WORK / "situations.csv"
BLIND, OUT_CSV = WORK / "blind_proof.json", PROC / "m7_messages.csv"
OPUS, OUT_META = WORK / "opus_labels.csv", PROC / "m7_messages_meta.json"
GUIDE, RAW = ROOT / "docs/labelling-guide.md", ROOT / "data/raw/bitext/bitext_hospitality.csv"
TRAIN = PROC / "bitext_train.csv"
ALLOWED = frozenset(INTENTS) | {"in_prompt", "not_in_prompt"}
GROUPS = ("in_prompt", "not_in_prompt")
OTHERS = (
    "varied_train.csv synthetic_val.csv synthetic_val_probes.csv "
    "synthetic_test.csv synthetic_test_probes.csv"
).split()
STEMS = "reserv cancel refund invoic complain shuttle luggage redeem facilit parking".split()
WORDS = frozenset(
    "pet pets menu menus offer offers price prices point points fee fees event events "
    "review reviews customer human agent checkin checkout".split()
)
_B = json.loads((CONFIG / "briefs.json").read_text(encoding="utf-8"))
BRIEFS = {k: v for g in ("in_list", "in_prompt", "not_in_prompt") for k, v in _B[g].items()}
TARGETS = {
    **{name: ("in_list", 10) for name in INTENTS},
    **{name: ("in_prompt", 5) for name in _B["in_prompt"]},
    **{name: ("not_in_prompt", 5) for name in _B["not_in_prompt"]},
}


def _read(name):
    return (CONFIG / name).read_text(encoding="utf-8").strip()


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def guide_text(path=GUIDE):
    return Path(path).read_text(encoding="utf-8").split("## Test set spec", 1)[0].rstrip() + "\n"


def situation_problem(text, guide):
    tokens = _words(text)
    padded = f" {' '.join(tokens)} "
    for name in (*INTENTS, *GROUPS):
        phrase = name.replace("_", " ")
        if f" {phrase} " in padded:
            return f"label name {phrase!r}"
    bad = next((t for t in tokens if any(t.startswith(x) for x in STEMS) or t in WORDS), None)
    if bad:
        return f"banned word {bad!r}"
    if len(tokens) >= 4:
        gt = _words(guide)
        if any(
            tuple(tokens[i : i + 4]) in {tuple(gt[j : j + 4]) for j in range(len(gt) - 3)}
            for i in range(len(tokens) - 3)
        ):
            return "4 words from the guide"
    return None


def _json(reply):
    text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", reply.strip()).strip()
    try:
        return json.loads(text)
    except ValueError:
        raise ValueError("not JSON") from None


def parse_labels(reply, n):
    obj = _json(reply)
    if not isinstance(obj, dict) or set(obj) != {str(i) for i in range(1, n + 1)}:
        raise ValueError("numbers 1..n must be exactly the keys")
    labels = [obj[str(i)] for i in range(1, n + 1)]
    if any(not isinstance(x, str) or x not in ALLOWED for x in labels):
        raise ValueError("unknown label")
    return labels


def load_situations(path=SITUATIONS):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["number"] = df["number"].astype(int)
    return df.sort_values("number").reset_index(drop=True)


def _inputs(processed=PROC, raw=RAW):
    opts = dict(dtype=str, keep_default_na=False, usecols=["text"])
    others = {n: pd.read_csv(Path(processed) / n, **opts) for n in OTHERS}
    return build_reference(raw, TRAIN), others


def near_copies(ref, new, others):
    od = new.sort_values("number").reset_index(drop=True)
    frame = od[["text"]].copy()
    frame["line"], frame["intent"] = od["number"].to_numpy(), ""
    chk = check_against_bitext(ref, frame)
    hits = {int(x): "bitext" for x, r in zip(chk["line"], chk["rejected"], strict=True) if r}
    for name, other in others.items():
        for p in similar_pairs(ref, frame, other[["text"]]):
            hits.setdefault(int(p["line_a"]), name)
    for p in similar_pairs(ref, frame):
        hits.setdefault(int(p["line_b"]), "new")
    return hits


def make_situations(journal, out=SITUATIONS):
    profiles = [p["id"] for p in json.loads(_read("profiles.json"))]
    guide, seen, rows = guide_text(), set(), []
    asys, atpl = _read("author.txt"), _read("author_task.txt")
    rsys, rtpl = _read("reviewer.txt"), _read("review_task.txt")
    for tg, (_group, n) in TARGETS.items():
        br, done, reasons = BRIEFS[tg], [], []
        for rnd in range(1, 5):
            need = n - len(done)
            if need == 0:
                break
            avoid = f" Avoid refused ideas: {'; '.join(reasons)}." if reasons else ""
            ap = atpl.format(brief=br, need=need, avoid=avoid)
            raw = journal.ask("author_situations", f"{tg}:r{rnd}", asys, ap)
            try:
                cand = _json(raw)
            except ValueError:
                cand = None
            if not isinstance(cand, list) or len(cand) != need:
                reasons = ["bad JSON list or wrong count"]
                continue
            texts = [x.strip() for x in cand]
            local, valid, refused = set(seen), [], []
            for t in texts:
                norm, prob = " ".join(_words(t)), situation_problem(t, guide)
                if prob is None and norm in local:
                    prob = "same as another situation"
                if prob:
                    refused.append(prob)
                else:
                    valid.append(t)
                    local.add(norm)
            if valid:
                body = "\n".join(f"{i}. {s}" for i, s in enumerate(valid, 1))
                rp = rtpl.format(g=guide, t=tg, b=br, s=body)
                reply = journal.ask("review_situations", f"{tg}:r{rnd}", rsys, rp)
                ks = set(map(str, range(1, len(valid) + 1)))
                try:
                    bad = _json(reply)
                    if not isinstance(bad, dict) or not set(bad) <= ks:
                        raise ValueError
                except (ValueError, TypeError, AttributeError):
                    bad = {str(i): "bad JSON from the reviewer" for i in range(1, len(valid) + 1)}
                ok_texts = [valid[i - 1] for i in range(1, len(valid) + 1) if str(i) not in bad]
                done += ok_texts
                seen.update(" ".join(_words(x)) for x in ok_texts)
                refused += [str(v) for v in bad.values()]
            reasons = refused
        if len(done) != n:
            raise ValueError(f"situations for {tg}: {len(done)} of {n}")
        for t in done:
            rows.append([len(rows) + 1, tg, profiles[len(rows) % len(profiles)], t])
    cols = ["number", "target", "profile", "situation"]
    pd.DataFrame(rows, columns=cols).to_csv(out, index=False, lineterminator="\n")
    return rows


def write_messages(journal, situations, ref, others, allow_calls=True):
    profiles = {p["id"]: p for p in json.loads(_read("profiles.json"))}
    system, wtpl = _read("writer.txt"), _read("writer_prompt.txt")
    attempts = {int(r.number): 1 for r in situations.itertuples()}
    by_number = {int(r.number): r for r in situations.itertuples()}
    replaced: Counter = Counter()
    while True:
        for number in sorted(attempts):
            key = f"{number}:{attempts[number]}"
            row, pr = by_number[number], profiles[by_number[number].profile]
            prompt = wtpl.format(a=pr["age"], m=pr["mood"], t=pr["typing"], s=row.situation)
            if allow_calls:
                journal.ask("write", key, system, prompt)
            else:
                _reply(journal, "write", key, system, prompt, False)
        texts = [journal.find("write", f"{n}:{attempts[n]}")[-1]["reply"] for n in sorted(attempts)]
        frame = pd.DataFrame(dict(number=sorted(attempts), text=texts))
        hits = near_copies(ref, frame, others)
        if not hits:
            return frame, dict(sorted(replaced.items()))
        for number, cause in sorted(hits.items()):
            replaced[cause] += 1
            if attempts[number] >= 3:
                raise ValueError(f"situation {number} is still near {cause} after 3 tries")
            attempts[number] += 1


def _reply(journal, step, key, system, prompt, allow_calls):
    saved = [r for r in journal.find(step, key) if r["system"] == system and r["prompt"] == prompt]
    if saved:
        return saved[-1]["reply"]
    if not allow_calls:
        raise ValueError(f"journal has no {step} reply for {key}")
    return journal.ask(step, key, system, prompt)


def _opus_labels(ids):
    df = pd.read_csv(OPUS, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["id", "label"] and set(df["id"]) == set(ids)
    return dict(zip(df["id"], df["label"], strict=True))


def label_messages(journal, rows, allow_calls=True):
    guide, rows = guide_text(), rows.reset_index(drop=True)
    labels_txt = ", ".join(sorted(ALLOWED))
    position = list(range(len(rows)))
    random.Random(42).shuffle(position)
    first = {}
    rsys = _read("reader.txt")
    for b, start in enumerate(range(0, len(position), 10)):
        batch = position[start : start + 10]
        msgs = "\n".join(f"{i}. {rows.iloc[j]['text']}" for i, j in enumerate(batch, 1))
        prompt = _read("reader_task.txt").format(guide=guide, labels=labels_txt, messages=msgs)
        reply = _reply(journal, "read_labels", f"b{b:02d}", rsys, prompt, allow_calls)
        first.update(zip(batch, parse_labels(reply, len(batch)), strict=True))
    opus = _opus_labels(rows["id"])
    recs = rows.to_dict("records")
    final, settled = [first[i] for i in range(len(recs))], {}
    osys, otpl = _read("opus_settler.txt"), _read("opus_settler_task.txt")
    for i, rec in enumerate(recs):
        choices = {first[i], rec["intended"], opus[rec["id"]]}
        if len(choices) == 1:
            continue
        cand = ", ".join(sorted(choices))
        prompt = otpl.format(g=guide, l=labels_txt, c=cand, x=rec["text"])
        key = f"s{int(rec['number']):03d}"
        reply = _reply(journal, "opus_settle", key, osys, prompt, allow_calls)
        obj = _json(reply)
        label, reason = obj.get("label"), obj.get("reason")
        if (label not in ALLOWED and label != "drop") or not str(reason or "").strip():
            raise ValueError(f"opus_settle {key}: bad reply")
        final[i] = label
        settled[label] = settled.get(label, 0) + 1
    ind = [r["intended"] for r in recs]
    our = [first[i] for i in range(len(recs))]
    opl = [opus[r["id"]] for r in recs]
    stats = dict(
        our_label_vs_intended=sum(a == b for a, b in zip(our, ind, strict=True)),
        opus_vs_intended=sum(a == b for a, b in zip(opl, ind, strict=True)),
        opus_vs_ours=sum(a == b for a, b in zip(opl, our, strict=True)),
        all_three_agree=sum(a == b == c for a, b, c in zip(our, ind, opl, strict=True)),
        disagreements=sum(len({a, b, c}) > 1 for a, b, c in zip(our, ind, opl, strict=True)),
        settled=settled,
    )
    return rows.assign(reader1=our, opus=opl, label=final), stats


def choose(rows):
    frame = rows.assign(rank=[hashlib.sha256(("42:" + i).encode()).hexdigest() for i in rows["id"]])
    inside = frame[frame["label"].isin(INTENTS)]
    off = frame[~frame["label"].isin(INTENTS)]
    if len(inside) < 200 or len(off) < 50:
        raise ValueError(f"too few messages: in-list {len(inside)}, off-list {len(off)}")
    while len(inside) > 200:
        counts = inside["label"].value_counts()
        top = sorted(counts[counts == counts.max()].index)[0]
        inside = inside.drop(inside[inside["label"] == top]["rank"].idxmax())
    base = pd.concat([off[off["label"] == g].sort_values("rank").head(25) for g in GROUPS])
    if len(base) < 50:
        base = pd.concat(
            [base, off[~off.index.isin(base.index)].sort_values("rank").head(50 - len(base))]
        )
    if len(base) < 50:
        raise ValueError(f"off-list after filling has only {len(base)}")
    out = pd.concat([inside, base]).sort_values("rank")
    return out[["id", "text", "label", "profile", "number"]].reset_index(drop=True)


def build_outputs(journal_path=JOURNAL, situations_path=SITUATIONS, allow_calls=False):
    ref, others = _inputs()
    journal = Journal(journal_path)
    situations = load_situations(situations_path)
    messages, replaced = write_messages(journal, situations, ref, others, allow_calls=allow_calls)
    intended = [t if TARGETS[t][0] == "in_list" else TARGETS[t][0] for t in situations["target"]]
    rows = messages.assign(intended=intended, profile=situations["profile"].to_numpy())
    rows["id"] = [message_id(t) for t in rows["text"]]
    labeled, agreement = label_messages(journal, rows, allow_calls=allow_calls)
    kept = choose(labeled[labeled["label"] != "drop"])
    inside = kept["label"].isin(INTENTS)
    out = kept[["text"]].copy()
    out["intent"] = kept["label"].where(inside, "")
    out["off_list_kind"] = kept["label"].where(~inside, "")
    csv_bytes = out.to_csv(index=False, lineterminator="\n").encode("utf-8")
    per_intent = {n: int((kept["label"] == n).sum()) for n in INTENTS}
    per_group = {g: int((kept["label"] == g).sum()) for g in GROUPS}
    per_profile = {str(k): int(v) for k, v in kept["profile"].value_counts().sort_index().items()}
    files = [situations_path, BLIND, OPUS]
    files += sorted(CONFIG.glob("*.json")) + sorted(CONFIG.glob("*.txt"))
    hashes = {"csv_sha256": hashlib.sha256(csv_bytes).hexdigest()}
    hashes["journal_sha256"] = hashlib.sha256(Path(journal_path).read_bytes()).hexdigest()
    for p in files:
        hashes[f"{Path(p).name}_sha256"] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    counts = {
        "rows": len(kept),
        "in_list": int(inside.sum()),
        "off_list": int((~inside).sum()),
        "per_intent": per_intent,
        "per_off_list_group": per_group,
        "per_profile": per_profile,
    }
    meta = {
        "written_by": "AI",
        "writer_model": MODEL,
        "date": json.loads(Path(journal_path).read_text().splitlines()[-1])["date"][:10],
        "counts": counts,
        "label_agreement": agreement,
        "near_copies_replaced_by_cause": replaced,
        "near_copies_left": len(near_copies(ref, kept, others)),
        "hashes": hashes,
    }
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return csv_bytes, meta_bytes, kept, meta


def freeze(check=False, csv_path=OUT_CSV, meta_path=OUT_META):
    csv_bytes, meta_bytes, _kept, meta = build_outputs()
    if check:
        pairs = ((Path(csv_path), csv_bytes), (Path(meta_path), meta_bytes))
        return all(p.exists() and p.read_bytes() == b for p, b in pairs), meta
    for path in (OUT_CSV, OUT_META):
        if Path(path).exists():
            raise ValueError(f"{path} already exists; not overwritten")
    Path(OUT_CSV).write_bytes(csv_bytes)
    Path(OUT_META).write_bytes(meta_bytes)
    return meta
