import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

MODEL = "opencode-go/deepseek-v4.1-flash"
DATA_HOME = str(Path.home() / ".local/share")


class LimitReached(RuntimeError):
    def __init__(self, message: str, retry_after_ms: int | float | None) -> None:
        super().__init__(message)
        self.message, self.retry_after_ms = message, retry_after_ms


class CallFailed(RuntimeError):
    pass


def environment(home: Path, config: dict) -> dict[str, str]:
    env = dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"), TMPDIR=os.environ.get("TMPDIR", "/tmp")
    )
    env |= dict(HOME=str(home), XDG_DATA_HOME=os.environ.get("XDG_DATA_HOME") or DATA_HOME)
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
    return env


def parse_output(stdout: str) -> tuple[str, int]:
    texts, tokens = [], 0
    for line in filter(None, map(str.strip, stdout.splitlines())):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            raise CallFailed("output is not JSON") from None
        part = event.get("part") or {}
        if event.get("type") == "text":
            texts.append(part.get("text", ""))
        elif event.get("type") == "step_finish":
            used = part.get("tokens") or {}
            cache = used.get("cache") or {}
            tokens += int(used.get("input") or 0) + int(cache.get("read") or 0)
        elif event.get("type") == "error":
            err = event.get("error") or {}
            etype = str(err.get("type", "error"))
            body = (err.get("response") or {}).get("body") or "{}"
            try:
                parsed = json.loads(body)
                retry = err.get("retryAfterMs") or parsed.get("retryAfterMs")
                retry = retry or (parsed.get("error") or {}).get("retryAfterMs")
            except (ValueError, TypeError, AttributeError):
                retry = err.get("retryAfterMs")
            if any(w in etype.lower() for w in ("quota", "limit", "rate")) or retry is not None:
                raise LimitReached(str(err.get("message") or etype), retry)
            raise CallFailed(etype)
    return "".join(texts), tokens


class Journal:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def find(self, step: str, key: str) -> list[dict]:
        if not self.path.exists():
            return []
        rows = [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines()]
        return [r for r in rows if r["step"] == step and r["key"] == key]

    def add(self, step, key, system, prompt, reply, tokens, seconds) -> dict:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        row = {"step": step, "key": key, "try": len(self.find(step, key)) + 1, "model": MODEL}
        row |= dict(date=stamp, system=system, prompt=prompt, reply=reply)
        row |= dict(input_tokens=tokens, seconds=round(seconds, 3))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def ask(self, step: str, key: str, system: str, prompt: str) -> str:
        for row in self.find(step, key):
            if row["system"] == system and row["prompt"] == prompt and row["reply"].strip():
                return row["reply"]
        limit = 400 + (len(system) + len(prompt)) / 2
        agent = {"plain": {"prompt": system, "permission": {"*": "deny"}}}
        config = {"agent": agent, "autoupdate": False}
        flags = ["opencode", "run", "--standalone", "--agent", "plain", "-m", MODEL]
        flags += ["--title", "t", "--format", "json"]
        base = Path(tempfile.mkdtemp(prefix="m7b4-"))
        (base / "home").mkdir()
        (base / "work").mkdir()
        try:
            opts = dict(cwd=base / "work", capture_output=True, text=True, timeout=300)
            opts["env"] = environment(base / "home", config)
            started = time.monotonic()
            done = subprocess.run(flags + [prompt], **opts)
            seconds = time.monotonic() - started
        except subprocess.TimeoutExpired:
            raise CallFailed("timeout") from None
        finally:
            shutil.rmtree(base, ignore_errors=True)
        reply, tokens = parse_output(done.stdout)
        reply = reply.strip()
        if tokens > limit:
            raise CallFailed(f"tokens {tokens} over limit {limit:.0f}")
        if not reply:
            raise CallFailed("empty reply")
        self.add(step, key, system, prompt, reply, tokens, seconds)
        return reply
