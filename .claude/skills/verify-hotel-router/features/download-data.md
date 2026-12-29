# Download data

Download data fetches the raw Bitext Hospitality CSV and the NLU++ hotel files into `data/raw/`, and skips any file that already exists, so a re-run is fast and changes nothing.

## Sub-features

- `download-fresh` saves every missing file and prints `saved <path>` for each.
- `download-skip` prints `skip <path>` for each file already present and writes nothing.
- `download-integrity` the saved Bitext file's sha256 matches `bitext.raw_file_sha256` in `results/data_report.json`.

## How to get to it (user POV)

- Run `uv run python scripts/01_download_data.py` from the repo root (README "Setup").

## Driving it with capture.sh

Preconditions:

- `uv sync` has exited 0. Network access to `huggingface.co` and `raw.githubusercontent.com`.
- For `download-fresh`: `data/raw/` does not exist in this checkout (a fresh worktree). Do not delete an existing `data/raw/` to get there; another run may be using it. Use a fresh worktree (`git worktree add <path>`, then `uv sync` there) instead. Every other recipe needs `data/raw/` present, so run `download-fresh` first or not at all.

- **Fresh fetch.** Run `.claude/skills/verify-hotel-router/scripts/capture.sh "$EVID" download -- uv run python scripts/01_download_data.py`. Exit `0`; stdout has 22 `saved` lines, the first `saved data/raw/bitext/bitext_hospitality.csv`, the last `saved data/raw/nlupp/hotels/fold19.json`. About 7 s.
- **Re-run skips.** Run `.claude/skills/verify-hotel-router/scripts/capture.sh "$EVID" download-again -- uv run python scripts/01_download_data.py`. Exit `0`; stdout has 22 `skip` lines and no `saved` line.
- **Integrity.** Run `.claude/skills/verify-hotel-router/scripts/doctor.sh`. The line `OK   raw Bitext present, sha256 matches bitext.raw_file_sha256 in results/data_report.json` appears.
- **Proof.** Run `ls -l data/raw/bitext data/raw/nlupp/hotels | tee "$EVID/download.ls"`. `bitext_hospitality.csv` is 16155404 bytes; `fold0.json` to `fold19.json` are present.

## Gotchas

- `skip` only checks that the file exists. A download cut off midway leaves a truncated file that every later run skips. The doctor's sha256 line is the only check that catches it; the fix is to delete that one file and re-run.
- The script has no flags and no dry-run: it always writes to this checkout's `data/raw/`. Two first-time downloads in one worktree at once can collide.
- The Bitext URL points at the dataset's `main` branch. If upstream changes the file, the sha256 check fails and every committed split becomes non-reproducible; report it, don't update the hash.
- NLU++ files are downloaded but not used by any later step. A cleanup that removes them from the script is pending; when it lands, update the counts here (22 lines, `fold19.json`) to the Bitext file alone.
