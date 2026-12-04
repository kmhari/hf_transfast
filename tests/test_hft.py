import argparse
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from huggingface_hub import HfApi, constants, snapshot_download

from hft.cli import MB, build_entries, config_globs, limit_files, main, parse_size, tune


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


CFGS = [{"config_name": "a", "data_files": [{"split": "train", "path": "a/t-*"}, {"split": "validation", "path": ["a/v1-*", "a/v2-*"]}]},
        {"config_name": "b", "default": True, "data_files": ["b/x-*"]},
        {"config_name": "c", "data_files": "c/*"}]


def test_config_globs():
    assert config_globs(CFGS, "a", None) == ["a/t-*", "a/v1-*", "a/v2-*"]
    assert config_globs(CFGS, "a", "validation") == ["a/v1-*", "a/v2-*"]
    assert config_globs(CFGS, "c", None) == ["c/*"]                      # plain str -> train
    assert config_globs(CFGS, None, "train") == ["b/x-*"]                # default: true
    assert config_globs([{"config_name": "default", "data_files": "d"}, CFGS[0]], None, None) == ["d"]
    assert config_globs(CFGS[:1], None, "train") == ["a/t-*"]            # the only config
    with pytest.raises(ValueError, match="available: a, b, c"):
        config_globs(CFGS, "zz", None)
    with pytest.raises(ValueError, match="available: train, validation"):
        config_globs(CFGS, "a", "test")
    with pytest.raises(ValueError, match="no default config"):
        config_globs(CFGS[::2], None, "train")
    with pytest.raises(ValueError, match="--include"):
        config_globs(None, "a", None)


def test_parse_size():
    assert parse_size("500M") == 500 * MB and parse_size("1.5t") == int(1.5 * 1024**4)
    assert parse_size("50GiB") == 50 * 1024**3 and parse_size("2kb") == 2048 and parse_size("123") == 123
    for bad in ["", "G", "5X", "-1", "1.2.3"]:
        with pytest.raises(argparse.ArgumentTypeError):
            parse_size(bad)


def test_limit_files():
    ss = [NS(rfilename=n, size=z) for n, z in [("c", 1), ("a", 5), ("b", 5), ("d", 1)]]
    names = lambda r: [s.rfilename for s in r]
    assert names(limit_files(ss, 2, None)) == ["a", "b"]
    assert names(limit_files(ss, None, 10)) == ["a", "b"]
    assert names(limit_files(ss, None, 9)) == ["a"]                    # stops at first exceeding, even if "c" would fit
    assert names(limit_files(ss, 3, 100)) == ["a", "b", "c"]
    assert limit_files(ss, None, 4) == [] and limit_files(ss, 0, None) == []
    assert [e.path for e in build_entries(_info(), "o/n", "dataset", "main", [], [], None, ["data/*"])] == ["data/x.parquet"]
    assert build_entries(_info(), "o/n", "dataset", "main", ["*.md"], [], None, ["data/*"]) == []  # intersection
    assert [e.path for e in build_entries(_info(), "o/n", "dataset", "main", [], [], None, max_files=1)] == ["README.md"]


def test_model_rejects_config():
    assert main(["get", "org/name", "--type", "model", "--config", "x"]) == 1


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


@pytest.mark.network
def test_config_split_and_max_files(online, tmp_path, capsys):
    assert main(["get", REPO, "--config", "clean", "--split", "validation", "--out", str(tmp_path)]) == 0
    assert [str(f.relative_to(tmp_path)) for f in tmp_path.rglob("*.parquet")] == ["clean/validation-00000-of-00001.parquet"]
    capsys.readouterr()
    assert main(["get", REPO, "--max-files", "1", "--dry-run"]) == 0
    assert "files: 1 " in capsys.readouterr().err
    assert main(["get", REPO, "--config", "nope", "--dry-run"]) == 1
    assert "available: clean)" in capsys.readouterr().err
