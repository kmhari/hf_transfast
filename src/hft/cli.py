"""hft: download Hugging Face repos with aria2c, into the HF cache layout or a plain dir."""
import argparse, hashlib, json, os, secrets, shutil, signal, socket, subprocess, sys, time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, constants, get_hf_file_metadata, get_token, hf_hub_url
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.file_download import _cache_commit_hash_for_specific_revision, repo_folder_name
from huggingface_hub.utils import filter_repo_objects
from tqdm import tqdm

MB = 1 << 20


@dataclass
class Entry:
    path: str          # path inside the repo
    size: int
    sha256: str | None  # LFS only
    etag: str          # lfs sha256, else git blob oid (same as huggingface_hub)
    url: str
    final: Path        # blob (cache mode) or out file
    link: Path | None  # snapshot symlink (cache mode)

    @property
    def tmp(self) -> Path:
        return self.final.with_name(self.final.name + ".incomplete")

    def is_complete(self, manifest: dict | None = None) -> bool:
        # manifest (out mode only): path -> etag of what we wrote; size alone can't see same-size upstream changes
        if manifest is not None and manifest.get(self.path) != self.etag:
            return False
        return self.final.exists() and self.final.stat().st_size == self.size and not self.final.with_name(self.final.name + ".aria2").exists()


def tune(sizes: list[int]) -> tuple[int, int]:
    """Return (x connections per file, j concurrent files) from pending file sizes."""
    n = len(sizes)
    if n == 0:
        return 1, 1
    med = sorted(sizes)[n // 2]
    if med < 20 * MB:        # many small files: parallelise across files
        return 4, min(n, 16)
    if med < 256 * MB:       # mid-size
        return 8, min(n, 8)
    return 16, min(n, 3)     # few big files: parallelise within a file


def build_entries(info, repo_id, repo_type, revision, include, exclude, out: Path | None) -> list[Entry]:
    sibs = list(filter_repo_objects(info.siblings or [], allow_patterns=include or None,
                                    ignore_patterns=exclude or None, key=lambda s: s.rfilename))
    if out:
        base = None
    else:
        base = Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=repo_id, repo_type=repo_type)
    entries = []
    for s in sibs:
        sha = s.lfs.sha256 if s.lfs else None
        etag = sha or s.blob_id
        url = hf_hub_url(repo_id, s.rfilename, repo_type=repo_type, revision=info.sha)
        if out:
            entries.append(Entry(s.rfilename, s.size, sha, etag, url, out / s.rfilename, None))
        else:
            entries.append(Entry(s.rfilename, s.size, sha, etag, url, base / "blobs" / etag,
                                 base / "snapshots" / info.sha / s.rfilename))
    return entries


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rpc(port, secret, method, *params):
    body = json.dumps({"jsonrpc": "2.0", "id": "h", "method": f"aria2.{method}", "params": [f"token:{secret}", *params]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/jsonrpc", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)["result"]


def run_aria2(todo: list[Entry], workdir: Path, x: int, j: int, token: str | None, base_done: int, start: int, total: int, nfiles: int) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    inp = workdir / "aria2.input"
    with open(os.open(inp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:  # 0600: may hold the token
        for e in todo:
            e.tmp.parent.mkdir(parents=True, exist_ok=True)
            f.write(f"{e.url}\n dir={e.tmp.parent}\n out={e.tmp.name}\n")
            if token:
                f.write(f" header=Authorization: Bearer {token}\n")
    port, secret = free_port(), secrets.token_hex(16)
    cmd = ["aria2c", f"--input-file={inp}", "--enable-rpc", f"--rpc-listen-port={port}", f"--rpc-secret={secret}",
           f"--split={x}", f"--max-connection-per-server={min(x, 16)}", f"--max-concurrent-downloads={j}",
           "--min-split-size=20M", "--continue=true", "--auto-file-renaming=false", "--allow-overwrite=true",
           "--file-allocation=none", "--max-tries=8", "--retry-wait=3", "--console-log-level=warn",
           "--summary-interval=0", "--follow-torrent=false", "--show-console-readout=false",
           "--download-result=hide", "--max-download-result=1000000", "--enable-color=false"]
    # own session: terminal Ctrl-C must not hit aria2c directly; we forward exactly one SIGINT
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=2)
    bar = tqdm(total=total, initial=start, unit="B", unit_scale=True, unit_divisor=1024, file=sys.stderr, mininterval=0.5,
               bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")
    try:
        last, failed = 0.0, False
        while proc.poll() is None:
            if time.time() - last >= 1:
                last = time.time()
                try:
                    keys = ["completedLength", "status"]
                    live = rpc(port, secret, "tellActive", keys) + rpc(port, secret, "tellWaiting", 0, 1000000, keys)
                    stopped = rpc(port, secret, "tellStopped", 0, 1000000, keys)
                    done = base_done + sum(int(d["completedLength"]) for d in live + stopped)
                    nd = sum(d["status"] == "complete" for d in stopped)
                    bar.n = min(max(done, start), total)  # start counts partial bytes already on disk
                    bar.set_postfix_str(f"{nfiles - len(todo) + nd}/{nfiles} files", refresh=False)
                    bar.refresh()
                    if not live and len(stopped) >= len(todo):  # RPC mode keeps aria2c alive; stop it ourselves
                        rpc(port, secret, "shutdown")
                        proc.wait(timeout=30)
                        failed = nd < len(todo)
                except (OSError, KeyError, ValueError):  # RPC not up yet / aria2 exiting / RPC error reply
                    pass
            time.sleep(0.2)
        if proc.returncode == 0 and not failed:
            bar.n = total
            bar.set_postfix_str(f"{nfiles}/{nfiles} files", refresh=False)
        bar.refresh()
        return 1 if failed else proc.returncode
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)  # graceful: aria2 writes .aria2 control files
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    finally:
        bar.close()
        inp.unlink(missing_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(8 * MB):
            h.update(chunk)
    return h.hexdigest()


def free_bytes(p: Path) -> int:
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def access_error(a, e) -> int:
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code in (401, 403) or isinstance(e, RepositoryNotFoundError):
        print(f"error: cannot access {a.repo_id} ({code or 'not found'}). Gated or private? Accept the terms on "
              f"{constants.ENDPOINT}/{'datasets/' if a.type == 'dataset' else ''}{a.repo_id} and run `hf auth login`.", file=sys.stderr)
    else:
        print(f"error: {e}", file=sys.stderr)
    return 1


def get(a) -> int:
    if not shutil.which("aria2c"):
        hint = "brew install aria2" if sys.platform == "darwin" else "apt install aria2"
        print(f"error: aria2c not found on PATH. Install it: {hint}", file=sys.stderr)
        return 2
    out = Path(a.out).expanduser().resolve() if a.out else None
    try:
        info = HfApi().repo_info(a.repo_id, repo_type=a.type, revision=a.revision, files_metadata=True)
    except (HfHubHTTPError, RepositoryNotFoundError) as e:
        return access_error(a, e)
    entries = build_entries(info, a.repo_id, a.type, a.revision, a.include, a.exclude, out)
    if not entries:
        print("error: no files match", file=sys.stderr)
        return 1
    # cache mode: files sharing an etag share one blob, download once
    mf = out / ".hft" / "manifest.json" if out else None
    manifest = json.loads(mf.read_text()) if mf and mf.exists() else {} if out else None
    todo, seen = [], set()
    for e in entries:
        if not e.is_complete(manifest) and e.final not in seen:
            seen.add(e.final)
            todo.append(e)
    total = sum(e.size for e in {e.final: e for e in entries}.values())
    remaining = sum(e.size - min(e.size, e.tmp.stat().st_blocks * 512 if e.tmp.exists() else 0) for e in todo)
    x, j = tune([e.size for e in todo])
    x, j = min(a.x or x, 16), a.j or j
    dest = out or (Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=a.repo_id, repo_type=a.type) / "snapshots" / info.sha)
    print(f"files: {len(entries)}  total: {total / MB:.1f} MiB  remaining: {remaining / MB:.1f} MiB  "
          f"pending files: {len(todo)}  -x {x} -j {j}\ndestination: {dest}", file=sys.stderr)
    if todo:  # gated repos expose metadata but 403 on files: check one file before aria2c starts
        try:
            get_hf_file_metadata(todo[0].url, token=get_token())
        except HfHubHTTPError as e:
            return access_error(a, e)
    if a.dry_run:
        return 0
    if remaining > free_bytes(dest):
        print(f"error: need {remaining / MB:.0f} MiB, only {free_bytes(dest) / MB:.0f} MiB free", file=sys.stderr)
        return 1

    bad = []
    if todo:
        root = out if out else todo[0].final.parent.parent
        base_done = total - sum(e.size for e in todo)
        rc = run_aria2(todo, root / ".hft", x, j, get_token(), base_done, total - remaining, total, len({e.final for e in entries}))
        if rc != 0:
            print(f"error: aria2c exited with {rc}; rerun the same command to resume", file=sys.stderr)
            return 1
        for e in todo:
            ok = e.tmp.exists() and e.tmp.stat().st_size == e.size
            if ok and a.verify and e.sha256:
                ok = sha256_file(e.tmp) == e.sha256
            if ok:
                os.replace(e.tmp, e.final)
                if out:
                    manifest[e.path] = e.etag
            else:
                bad.append(e.path)
                e.tmp.unlink(missing_ok=True)
                e.tmp.with_name(e.tmp.name + ".aria2").unlink(missing_ok=True)
        if out:
            mf.parent.mkdir(parents=True, exist_ok=True)
            mf.write_text(json.dumps(manifest))
        elif not any((root / ".hft").iterdir()):
            (root / ".hft").rmdir()
        for path in bad:
            print(f"error: {path}: size/checksum mismatch, deleted", file=sys.stderr)
    if not out:
        repo_dir = entries[0].final.parent.parent
        for e in entries:
            if not e.final.exists():  # failed verify
                continue
            e.link.parent.mkdir(parents=True, exist_ok=True)
            if not e.link.is_symlink() or not e.link.exists():  # same as _create_symlink: relative link
                e.link.unlink(missing_ok=True)
                e.link.symlink_to(os.path.relpath(e.final, e.link.parent))
        if not bad:
            _cache_commit_hash_for_specific_revision(str(repo_dir), a.revision, info.sha)
    if bad:
        return 1
    print(dest)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hft", description="Fast Hugging Face downloads via aria2c")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get", help="download a repo")
    g.add_argument("repo_id")
    g.add_argument("--type", choices=["dataset", "model"], default="dataset")
    g.add_argument("--revision", default="main")
    g.add_argument("--include", action="append", default=[], metavar="GLOB")
    g.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    g.add_argument("--out", metavar="DIR")
    g.add_argument("-x", type=int, help="connections per file (auto if omitted)")
    g.add_argument("-j", type=int, help="concurrent files (auto if omitted)")
    g.add_argument("--verify", action="store_true", help="sha256-check LFS files")
    g.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    signal.signal(signal.SIGINT, signal.default_int_handler)  # background launchers may leave SIGINT ignored
    try:
        return get(a)
    except KeyboardInterrupt:
        print("\ninterrupted; rerun the same command to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
