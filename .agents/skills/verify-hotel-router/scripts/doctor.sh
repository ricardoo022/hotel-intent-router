#!/usr/bin/env bash
# Read-only check: is this checkout worth driving? Prints one line per check; exits 1 if any FAIL.
# Usage: .agents/skills/verify-hotel-router/scripts/doctor.sh   (run from anywhere inside the repo)
set -u
ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "FAIL not inside a git checkout"; exit 1; }
cd "$ROOT" || exit 1
RAW=data/raw/bitext/bitext_hospitality.csv
fails=0
ok()   { echo "OK   $*"; }
fail() { echo "FAIL $*"; fails=$((fails + 1)); }
warn() { echo "WARN $*"; }

command -v uv >/dev/null && ok "uv $(uv --version | cut -d' ' -f2)" || fail "uv not on PATH: install uv (https://docs.astral.sh/uv/)"

echo "repo $ROOT @ $(git rev-parse --short HEAD) ($(git branch --show-current))"

if [ -x .venv/bin/python ]; then
  v=$(.venv/bin/python -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
  case "$v" in 3.12.*) ok "python $v in .venv" ;; *) fail "python $v in .venv, expected 3.12.x (.python-version)" ;; esac
  if .venv/bin/python -c 'import hotel_router.bitext, hotel_router.synthetic, pandas, sklearn' 2>/dev/null; then
    ok "hotel_router, pandas, sklearn import"
  else
    fail "imports fail: run 'uv sync'"
  fi
else
  fail ".venv missing: run 'uv sync'"
fi

RAW_SHA=$(.venv/bin/python -c 'import json; print(json.load(open("results/data_report.json"))["bitext"]["raw_file_sha256"])' 2>/dev/null)
if [ -z "$RAW_SHA" ]; then
  fail "results/data_report.json has no bitext.raw_file_sha256 to check the raw file against"
elif [ -f "$RAW" ]; then
  sha=$(shasum -a 256 "$RAW" | cut -d' ' -f1)
  if [ "$sha" = "$RAW_SHA" ]; then ok "raw Bitext present, sha256 matches bitext.raw_file_sha256 in results/data_report.json"
  else fail "raw Bitext sha256 $sha differs (truncated download or upstream change): delete $RAW and rerun scripts/01_download_data.py"; fi
else
  fail "raw Bitext missing: run 'uv run python scripts/01_download_data.py'"
fi

for f in data/processed/bitext_{train,val,test}.csv data/processed/synthetic_{val,val_probes,test,test_probes}.csv \
         data/processed/synthetic_{val,test}_review.json results/data_report.json; do
  [ -f "$f" ] || fail "committed file missing: $f"
done
if .venv/bin/python -c 'import json,sys; d=json.load(open("results/data_report.json")); sys.exit(0 if {"bitext","synthetic"} <= d.keys() else 1)' 2>/dev/null; then
  ok "committed outputs present; data_report.json has bitext + synthetic sections"
else
  fail "results/data_report.json unreadable or missing a section"
fi

dirty=$(git status --porcelain -- data/processed results)
if [ -z "$dirty" ]; then ok "data/processed and results/ match HEAD (reference for byte comparisons)"
else warn "data/processed or results/ differ from HEAD; byte comparisons are against the working copy:"; echo "$dirty"; fi

[ "$fails" -eq 0 ] && echo "DOCTOR PASSED" || echo "DOCTOR FAILED ($fails)"
exit $((fails > 0))
