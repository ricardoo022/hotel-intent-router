#!/usr/bin/env bash
# Run one command and keep its proof: <evidence-dir>/<step>.{cmd,out,err,exit}. Echoes stdout+stderr, returns the command's exit code.
# Usage: .claude/skills/verify-hotel-router/scripts/capture.sh <evidence-dir> <step> -- <command...>
set -u
[ $# -ge 4 ] && [ "$3" = "--" ] || { echo "usage: capture.sh <evidence-dir> <step> -- <command...>" >&2; exit 2; }
dir=$1 step=$2; shift 3
mkdir -p "$dir"
[ -e "$dir/$step.exit" ] && { echo "capture.sh: $dir/$step.* already exists; pick a new step name (e.g. $step-2) so earlier proof is kept" >&2; exit 2; }
printf '%q ' "$@" > "$dir/$step.cmd"; echo >> "$dir/$step.cmd"
"$@" > "$dir/$step.out" 2> "$dir/$step.err"
code=$?
echo "$code" > "$dir/$step.exit"
cat "$dir/$step.out"
[ -s "$dir/$step.err" ] && { echo "--- stderr (last 5 lines)"; tail -5 "$dir/$step.err"; }
echo "--- $step exit $code (proof in $dir/$step.*)"
exit "$code"
