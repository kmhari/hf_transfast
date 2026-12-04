# hft

Fast Hugging Face dataset/model downloads by driving `aria2c` (multi-connection, resumable).

## Install

    brew install aria2            # or: apt install aria2
    uv tool install hf-transfast  # installs the `hft` command

Or `pipx install hf-transfast`. Latest from GitHub: `uv tool install git+https://github.com/kmhari/hf_transfast`.
One-off run, no install: `uvx --from hf-transfast hft get ...`. Upgrade: `uv tool upgrade hf-transfast`.
Needs Python 3.13+ (uv fetches it if missing).

## Usage

    hft get REPO_ID [--type dataset|model] [--revision REF] [--include GLOB ...] [--exclude GLOB ...]
                    [--config NAME] [--split NAME] [--max-files N] [--max-size SIZE]
                    [--out DIR] [-x N] [-j N] [--verify] [--dry-run]

    hft get HuggingFaceFW/fineweb-edu --include 'sample/10BT/000_*' --dry-run
    hft get openai-community/gpt2 --type model --include model.safetensors --verify
    hft get org/data --out ./data
    hft get HuggingFaceFW/fineweb-edu --config sample-10BT --dry-run
    hft get hf-internal-testing/librispeech_asr_dummy --config clean --split validation
    hft get HuggingFaceFW/fineweb-edu --config sample-10BT --max-files 3
    hft get HuggingFaceFW/fineweb-edu --config sample-10BT --max-size 5G --dry-run

- `--type` default `dataset`. `--include/--exclude` are repeatable fnmatch globs (as in `snapshot_download`).
- `--config NAME` (datasets only) selects a config from the dataset card's `configs:` (its `data_files` globs); must also match `--include`.
  `--split NAME` keeps one split (of the default config if `--config` is omitted: `default: true`, else `default`, else the only one).
- `--max-files N` / `--max-size SIZE` (`500M`, `50G`, `1.5T`, bytes; 1024-based) take matched files in path order until the next
  would exceed a limit. Applied to the whole matched set, so a rerun after a partial download picks the same files.
- Default destination is the normal HF cache (`HF_HUB_CACHE`, endpoint `HF_ENDPOINT`, token from `hf auth login`/`HF_TOKEN`),
  so `snapshot_download(..., local_files_only=True)` finds the result. `--out DIR` writes plain files to `DIR/path`.
- `-x` connections per file (max 16), `-j` concurrent files. Auto-tuned from the pending files if omitted:
  median < 20 MB: `-x 4 -j min(n,16)`; < 256 MB: `-x 8 -j min(n,8)`; else `-x 16 -j min(n,3)`.
- `--verify` sha256-checks LFS files (size is always checked). `--dry-run` prints counts, sizes, `-x/-j`, destination.
- Exit: 0 ok, 1 failure, 2 `aria2c` missing, 130 interrupted. The last stdout line is the snapshot / out path; progress goes to stderr.
- Always resolves the latest commit of `--revision` (no pinning). Gated/private repos need an accepted licence + token.

## Resume

Data is written to `<blob>.incomplete` (cache) or `<file>.incomplete` (`--out`) next to an aria2 `.aria2` control file.
Ctrl-C stops aria2c cleanly (control files saved), exits 130, and renames nothing. Re-run the same command: complete files
are skipped, partial ones continue where they stopped. Only after size (and `--verify` sha256) checks are files renamed
into place and the snapshot symlinks and `refs/<revision>` written.

The token is written to a 0600 aria2 input file under `.hft/` (removed on exit), not to the command line.

## License

MIT
