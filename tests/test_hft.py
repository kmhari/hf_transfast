import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from huggingface_hub import HfApi, constants, snapshot_download

from hft.cli import MB, build_entries, main, tune


def test_tune():
    assert tune([]) == (1, 1)
    assert tune([1 * MB] * 1000) == (4, 16)       # many small: high -j, low -x
    assert tune([1 * MB] * 5) == (4, 5)
    assert tune([100 * MB] * 20) == (8, 8)
    assert tune([2000 * MB] * 10) == (16, 3)      # few big: low -j, high -x
    assert tune([2000 * MB]) == (16, 1)


def _info():
    lfs = NS(sha256="a" * 64)
    return NS(sha="c" * 40, siblings=[
        NS(rfilename="data/x.parquet", size=10, blob_id="b1", lfs=lfs),
        NS(rfilename="README.md", size=5, blob_id="b2", lfs=None)])


def test_paths_and_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    es = build_entries(_info(), "org/name", "dataset", "main", [], [], None)
    base = tmp_path / "datasets--org--name"
    assert es[0].etag == "a" * 64 and es[1].etag == "b2"            # lfs sha256 vs git blob oid
    assert es[0].final == base / "blobs" / ("a" * 64)
    assert es[0].tmp == base / "blobs" / ("a" * 64 + ".incomplete")
    assert es[0].link == base / "snapshots" / ("c" * 40) / "data/x.parquet"
    assert es[0].url == f"{constants.ENDPOINT}/datasets/org/name/resolve/{'c' * 40}/data/x.parquet"
    m = build_entries(_info(), "org/name", "model", "main", [], [], None)
    assert m[0].url == f"{constants.ENDPOINT}/org/name/resolve/{'c' * 40}/data/x.parquet"
    assert "models--org--name" in str(m[0].final)


def test_filters_and_out(tmp_path):
    es = build_entries(_info(), "org/name", "dataset", "main", ["data/*"], [], tmp_path)
    assert [e.path for e in es] == ["data/x.parquet"] and es[0].final == tmp_path / "data/x.parquet"
    es = build_entries(_info(), "org/name", "dataset", "main", [], ["*.md"], tmp_path)
    assert [e.path for e in es] == ["data/x.parquet"]


REPO = "hf-internal-testing/librispeech_asr_dummy"


@pytest.fixture
def online():
    try:
        HfApi().repo_info(REPO, repo_type="dataset")
    except Exception:
        pytest.skip("offline")


@pytest.mark.network
def test_cache_compat(online, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    assert main(["get", REPO, "--verify"]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    snap = snapshot_download(REPO, repo_type="dataset", local_files_only=True, cache_dir=tmp_path)
    assert Path(snap) == Path(last)
    assert os.path.islink(Path(snap) / "README.md") and not os.path.isabs(os.readlink(Path(snap) / "README.md"))
    assert (tmp_path / "datasets--hf-internal-testing--librispeech_asr_dummy/refs/main").read_text() == Path(snap).name
    assert main(["get", REPO]) == 0  # rerun: everything skipped


@pytest.mark.network
def test_out_dir(online, tmp_path):
    assert main(["get", REPO, "--out", str(tmp_path), "--include", "clean/*", "--verify"]) == 0
    assert (tmp_path / "clean/validation-00000-of-00001.parquet").stat().st_size == 9192059
    assert not list(tmp_path.rglob("*.incomplete")) and not list(tmp_path.rglob("*.aria2"))


def test_manifest_detects_same_size_change(tmp_path):
    e = build_entries(_info(), "org/name", "dataset", "main", ["data/*"], [], tmp_path)[0]
    e.final.parent.mkdir(parents=True)
    e.final.write_bytes(b"x" * e.size)
    assert e.is_complete()                              # size-only (cache mode)
    assert e.is_complete({e.path: e.etag})
    assert not e.is_complete({})                        # not in manifest
    assert not e.is_complete({e.path: "other-etag"})    # same size, upstream changed


@pytest.mark.network
def test_verify_deletes_bad_keeps_good(online, tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "datasets--hf-internal-testing--librispeech_asr_dummy"
    blob = repo / "blobs" / "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"  # clean/ parquet
    blob.parent.mkdir(parents=True)
    Path(f"{blob}.incomplete").write_bytes(os.urandom(9192059))  # full size, no .aria2: aria2c treats it as done
    assert main(["get", REPO, "--verify"]) == 1
    assert not blob.exists() and not Path(f"{blob}.incomplete").exists()
    assert len(list((repo / "blobs").iterdir())) == 2 and not (repo / "refs").exists()  # good files kept, no ref
    assert main(["get", REPO, "--verify"]) == 0 and blob.exists() and (repo / "refs/main").exists()
