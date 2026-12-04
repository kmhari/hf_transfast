#!/usr/bin/env bash
# Wall-clock benchmark: `hft get` (aria2c) vs `hf download` (hf_xet), fresh temp cache per run.
# Usage: bench/bench.sh REPO_ID TYPE INCLUDE_GLOB [RUNS=1]
# Env:   TOOLS="hft hf" (subset to run), HFT_ARGS="-x 16 -j 8" (extra args for hft)
set -euo pipefail

[ $# -ge 3 ] || { echo "usage: $0 REPO_ID TYPE INCLUDE_GLOB [RUNS=1]" >&2; exit 2; }
REPO=$1 TYPE=$2 GLOB=$3 RUNS=${4:-1}
TOOLS=${TOOLS:-"hft hf"}
HFT_ARGS=${HFT_ARGS:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)

now() { perl -MTime::HiRes=time -e 'printf "%.3f", time'; }

# Sum of blob sizes in cache (blobs only, so snapshot symlinks are not double counted).
blob_bytes() {
  find "$1" -path '*/blobs/*' -type f -print0 | { xargs -0 -n 200 sh -c 'for f; do stat -f %z "$f" 2>/dev/null || stat -c %s "$f"; done' _ || true; } |
    awk '{s+=$1} END{printf "%d", s}'
}

run_tool() { # $1=tool; prints "secs bytes" or "FAIL"/"SKIP"
  local tool=$1 cache xet t0 t1 rc=0
  cache=$(mktemp -d); xet=$(mktemp -d)
  # HF_XET_CACHE too: xet keeps a chunk cache outside HF_HUB_CACHE that would favour later hf runs.
  export HF_HUB_CACHE=$cache HF_XET_CACHE=$xet
  unset HF_HUB_ENABLE_HF_TRANSFER
  t0=$(now)
  case $tool in
    hft) # shellcheck disable=SC2086
         uv run --project "$ROOT" hft get "$REPO" --type "$TYPE" --include "$GLOB" $HFT_ARGS >&2 || rc=$? ;;
    hf)  hf download "$REPO" --repo-type "$TYPE" --include "$GLOB" >&2 || rc=$? ;;
  esac
  t1=$(now)
  if [ $rc -ne 0 ]; then echo "FAIL rc=$rc"; else
    echo "$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') $(blob_bytes "$cache")"
  fi
  rm -rf "$cache" "$xet"
}

avail=""
for t in $TOOLS; do
  case $t in
    hft) if uv run --project "$ROOT" hft --help >/dev/null 2>&1; then avail="$avail hft"
         else echo "SKIP hft: 'uv run hft' not available yet in $ROOT" >&2; fi ;;  # also warms uv env
    hf)  if command -v hf >/dev/null; then avail="$avail hf"; else echo "SKIP hf: not on PATH" >&2; fi ;;
    *)   echo "unknown tool: $t" >&2; exit 2 ;;
  esac
done
[ -n "$avail" ] || { echo "no tools to run" >&2; exit 1; }

rows=""
for ((i = 1; i <= RUNS; i++)); do
  order=$avail
  if [ $((i % 2)) -eq 0 ]; then order=$(printf '%s\n' $avail | awk '{a[NR]=$0} END{for(j=NR;j>0;j--) printf "%s ", a[j]}'); fi
  for t in $order; do
    echo ">> run $i/$RUNS: $t" >&2
    res=$(run_tool "$t")
    rows="$rows$i $t $res"$'\n'
  done
done

printf '\n%s (%s) include=%s\n' "$REPO" "$TYPE" "$GLOB"
printf '%-4s %-5s %9s %8s %8s\n' run tool seconds GB MB/s
printf '%s' "$rows" | while read -r run tool a b _; do
  case $a in
    FAIL) printf '%-4s %-5s %s\n' "$run" "$tool" "FAIL ($a $b)" ;;
    *) [ "$b" -gt 0 ] || echo "warning: $tool downloaded 0 bytes (run $run) - check include glob / tool" >&2
       awk -v r="$run" -v t="$tool" -v s="$a" -v b="$b" 'BEGIN{printf "%-4s %-5s %9.2f %8.3f %8.1f\n", r,t,s,b/1e9,(s>0?b/1e6/s:0)}' ;;
  esac
done
