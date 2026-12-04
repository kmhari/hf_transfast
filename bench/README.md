# hft vs hf download benchmark

`bench/bench.sh REPO_ID TYPE INCLUDE_GLOB [RUNS=1]` times `hft get` (aria2c) against
`hf download` (hf_xet) on the same files. Each run uses a fresh temp `HF_HUB_CACHE`
(and `HF_XET_CACHE`, so xet's chunk cache cannot help later runs), deleted afterwards.
`~/.cache/huggingface` is never touched. Tool order alternates every run.

Env: `TOOLS="hft hf"` picks tools, `HFT_ARGS="-x 16 -j 8"` adds hft flags.
Seconds include `hf`/`hft` process startup. Bytes are summed from cache `blobs/`.

## Suggested cases (sizes checked via the Hub API)

1. LFS-heavy / Xet-backed, few big files (one 2.15 GB parquet):

       bench/bench.sh HuggingFaceFW/fineweb-edu dataset 'sample/10BT/000_*' 3

2. Many small files (460 files, ~491 MB):

       bench/bench.sh huggingface/documentation-images dataset '*' 3

Quick smoke test (17 MB): `bench/bench.sh rajpurkar/squad dataset '*.parquet'`

Use a quiet network; first-run CDN warmth can skew run 1, so use RUNS >= 3.
