# hft

Fast, resumable Hugging Face downloads. `hft` drives [`aria2c`](https://aria2.github.io/) with many connections per file
and many files at once, and writes into the normal HF cache so `datasets`, `transformers` and `snapshot_download`
find the files as if `hf download` had fetched them.

- **Stop and resume:** press Ctrl-C, then run the same command again. Finished files are skipped and partial ones continue.
- **Pick what you need:** dataset configs and splits from the dataset card, globs, or a file count / size limit.
- **Safe:** sizes are always checked, sha256 on `--verify`. Disk space and repo access are checked before anything downloads.
- **Datasets and models**, gated and private repos (with a token), `HF_ENDPOINT` mirrors.

## Speed

Wall clock against `hf download` (hf_xet), fresh cache each run, one run per case:

| Case | Host | hft | hf download | Speedup |
| --- | --- | --- | --- | --- |
| fineweb-edu `sample/10BT/000_*` (2.15 GB, 1 file) | Mac, home internet | 60.5 s | 209.7 s | 3.5× |
| fineweb-edu `sample/10BT/000_*` (2.15 GB, 1 file) | Linux box | 50.9 s | 77.0 s | 1.5× |
| huggingface/documentation-images (7.57 GB, many files) | Mac, home internet | 337.4 s | 774.8 s | 2.3× |
| huggingface/documentation-images (7.57 GB, many files) | Linux box | 234.5 s | 2228.8 s | 9.5× |

The gain is largest on repos with many files. Run your own with [`bench/bench.sh`](bench/README.md).

## Install

    brew install aria2            # or: apt install aria2
    uv tool install hf-transfast  # installs the `hft` command

- Without uv: `pipx install hf-transfast`.
- Latest from GitHub: `uv tool install git+https://github.com/kmhari/hf_transfast`.
- One-off run, no install: `uvx --from hf-transfast hft get ...`.
- Upgrade: `uv tool upgrade hf-transfast`.
- Needs Python 3.13+ (uv fetches it if missing) and `aria2c` on `PATH`.

## Quick start

    hft get HuggingFaceFW/fineweb-edu --config sample-10BT --dry-run   # what would download, and how big
    hft get HuggingFaceFW/fineweb-edu --config sample-10BT             # download it into the HF cache
    hft get openai-community/gpt2 --type model --include '*.safetensors' --verify
    hft get org/data --out ./data                                      # plain files instead of the cache

The last line printed on stdout is the snapshot folder (or the `--out` folder), so scripts can use
`path=$(hft get ...)`. Progress goes to stderr as one overall bar.

## Choosing what to download

All filters combine: a file must match `--config`/`--split` **and** `--include`, must not match `--exclude`, and then the
`--max-*` limits apply. Check the selection with `--dry-run` first.

**By config and split** (datasets only). These come from the `configs:` list in the dataset card (README) YAML,
the same names `datasets.load_dataset(repo, name, split=...)` uses.

    hft get HuggingFaceFW/fineweb-edu --config sample-10BT
    hft get hf-internal-testing/librispeech_asr_dummy --config clean --split validation

- `--split` without `--config` uses the default config: the one marked `default: true`, else one named `default`,
  else the only one.
- An unknown name prints the available configs or splits.

**By glob.** `--include` / `--exclude` are repeatable fnmatch globs on repo paths, as in `snapshot_download`.

    hft get HuggingFaceFW/fineweb-edu --include 'sample/10BT/00[0-4]_*'   # shards 000-004
    hft get org/data --exclude '*/test-*'

**By count or size.** Takes matched files in path order and stops before the first one that would pass a limit.

    hft get HuggingFaceFW/fineweb-edu --config sample-10BT --max-files 3
    hft get HuggingFaceFW/fineweb-edu --config sample-10BT --max-size 5G

- SIZE is `500M`, `50G`, `1.5T` or plain bytes (1024-based).
- The limit counts every matched file, not just the ones left to download, so a resumed run picks the same files.

**Columns or rows** of parquet files are out of scope: hft downloads whole files. For that, DuckDB fetches only
the byte ranges it needs:

    duckdb -c "COPY (SELECT text, url FROM 'hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_*.parquet') TO 'text.parquet'"

## Options

| Flag | Meaning |
| --- | --- |
| `--type dataset\|model` | Repo type. Default `dataset`. |
| `--revision REF` | Branch, tag or commit. Default `main`; resolved to its latest commit on each run. |
| `--config NAME` / `--split NAME` | Dataset config / split from the dataset card. |
| `--include GLOB` / `--exclude GLOB` | Repeatable path globs. |
| `--max-files N` / `--max-size SIZE` | Limit the matched files, in path order. |
| `--out DIR` | Write plain files to `DIR/<path>` instead of the HF cache. |
| `-x N` | Connections per file (max 16). |
| `-j N` | Files downloaded at once. |
| `--verify` | sha256-check LFS files after download. |
| `--dry-run` | Print file count, sizes, `-x`/`-j` and destination, then exit. |

`-x` and `-j` are auto-tuned from the median size of the pending files when omitted:
under 20 MB → `-x 4 -j min(n,16)`; under 256 MB → `-x 8 -j min(n,8)`; otherwise `-x 16 -j min(n,3)`.

Environment: `HF_HUB_CACHE` (cache location), `HF_ENDPOINT` (mirror), token from `hf auth login` or `HF_TOKEN`.

Exit codes: `0` ok, `1` failure, `2` `aria2c` missing, `130` interrupted.

## Resume and checks

- Data is written to `<blob>.incomplete` (cache) or `<file>.incomplete` (`--out`), next to an aria2 `.aria2`
  control file. HF tools treat any file in `blobs/` as finished, so partial data never sits there under its final name.
- Ctrl-C stops aria2c cleanly, saves the control files and exits 130. Run the same command again to continue.
- A file is renamed into place only after its size matches (and its sha256, with `--verify`). A bad file is deleted
  and reported, the good ones are kept, and the next run fetches only what is missing.
- Snapshot symlinks and `refs/<revision>` are written only when every file is good, so the HF cache never points at
  half a snapshot.
- With `--out`, a manifest at `DIR/.hft/manifest.json` records each file's etag, so a file that changed upstream
  is fetched again even if its size is the same.
- Before downloading, hft refuses if the free disk space is less than what is left to fetch, and checks access to
  one file so a gated repo fails with a clear message instead of a stream of 403s.
- The token goes into a 0600 aria2 input file under `.hft/` (removed on exit), never onto the command line.
- Without `--verify`, only sizes are checked. Non-LFS files have no sha256 on HF, so `--verify` checks only their size.

## Development

    uv sync
    uv run pytest -q              # unit tests + network tests (need internet and aria2c)
    uv run pytest -q -m 'not network'

## License

MIT
