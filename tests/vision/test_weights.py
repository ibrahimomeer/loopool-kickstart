"""The weights scanner reads pickle opcodes without running them. These tests build pickles that WOULD be
dangerous if loaded, and check the scanner flags them. Nothing here ever unpickles anything."""

from __future__ import annotations

import collections
import pickle
import zipfile
from pathlib import Path

import pytest

from loopool.vision.weights import main, scan_pickle_bytes, scan_weights


def make_pt(path: Path, payload: bytes, name: str = "archive/data.pkl") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, payload)
        z.writestr("archive/version", "3\n")
    return path


class _RunsACommand:
    def __reduce__(self):
        import os

        return (os.system, ("echo pwned",))


class _Evals:
    def __reduce__(self):
        return (eval, ("1+1",))


class _Opens:
    def __reduce__(self):
        return (open, ("/etc/passwd",))


def test_a_normal_checkpoint_is_clean(tmp_path):
    payload = pickle.dumps({"model": collections.OrderedDict(a=1), "names": {0: "ball"}}, protocol=2)
    r = scan_weights(make_pt(tmp_path / "ok.pt", payload))
    assert r.ok and r.pickles_scanned == 1
    assert ("collections", "OrderedDict") in r.imports


@pytest.mark.parametrize(("evil", "needle"), [(_RunsACommand, "system"), (_Evals, "eval"), (_Opens, "open")])
@pytest.mark.parametrize("protocol", [2, 4])
def test_dangerous_imports_are_refused(tmp_path, evil, needle, protocol):
    r = scan_weights(make_pt(tmp_path / "bad.pt", pickle.dumps(evil(), protocol=protocol)))
    assert not r.ok
    assert any(needle in d for d in r.denied), r.denied


class _ImportsADottedName:
    def __reduce__(self):
        from torch._utils import _import_dotted_name

        return (_import_dotted_name, ("os.system",))


class _WritesAFile:
    def __reduce__(self):
        return (Path.write_text, (Path("/tmp/x"), "hi"))


@pytest.mark.parametrize("protocol", [2, 4])
def test_look_alike_torch_and_pathlib_helpers_that_can_run_code_are_refused(tmp_path, protocol):
    for evil in (_ImportsADottedName, _WritesAFile):
        r = scan_weights(make_pt(tmp_path / f"{evil.__name__}.pt", pickle.dumps(evil(), protocol=protocol)))
        assert not r.ok, evil.__name__
        assert r.denied or r.unknown


def test_a_real_torch_save_file_passes(tmp_path):
    """What torch.save writes for a small conv net (the same kind of imports a YOLO checkpoint has)."""
    import torch

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, 3), torch.nn.BatchNorm2d(2), torch.nn.SiLU(), torch.nn.MaxPool2d(2)
    )
    path = tmp_path / "net.pt"
    torch.save({"model": model, "names": collections.OrderedDict(a=1)}, path)
    r = scan_weights(path)
    assert r.ok, (r.denied, r.unknown, r.problems)
    assert ("torch._utils", "_rebuild_parameter") in r.imports


def test_the_nested_pickle_loader_torch_uses_for_plain_pickles_is_refused(tmp_path):
    """pickle.dumps(tensor) routes through torch.storage._load_from_bytes, which unpickles again: not allowed."""
    import torch

    r = scan_weights(make_pt(tmp_path / "plain.pt", pickle.dumps(torch.zeros(2), protocol=2)))
    assert not r.ok and "torch.storage._load_from_bytes" in r.unknown


def test_unknown_modules_are_refused_too(tmp_path):
    r = scan_weights(
        make_pt(tmp_path / "odd.pt", pickle.dumps(_Evals.__mro__[0], protocol=4))
    )  # imports this test module
    assert not r.ok and r.unknown


def test_safe_builtins_are_allowed(tmp_path):
    r = scan_weights(make_pt(tmp_path / "set.pt", pickle.dumps({1, 2, 3}, protocol=2)))
    assert r.ok


def test_a_raw_pickle_file_is_scanned_as_well(tmp_path):
    p = tmp_path / "raw.pt"
    p.write_bytes(pickle.dumps(_RunsACommand(), protocol=2))
    assert not scan_weights(p).ok


def test_garbage_and_empty_archives_are_not_ok(tmp_path):
    g = tmp_path / "junk.pt"
    g.write_bytes(b"\x00\x01 not a pickle at all")
    assert not scan_weights(g).ok
    z = tmp_path / "empty.pt"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("readme.txt", "hello")
    r = scan_weights(z)
    assert not r.ok and any("no pickle" in p for p in r.problems)


def test_report_has_a_hash_and_size(tmp_path):
    p = make_pt(tmp_path / "ok.pt", pickle.dumps([1, 2], protocol=2))
    r = scan_weights(p)
    assert len(r.sha256) == 64 and r.size == p.stat().st_size


def test_scan_pickle_bytes_never_executes(tmp_path):
    marker = tmp_path / "ran"

    class Touch:
        def __reduce__(self):
            return (Path.touch, (marker,))

    from loopool.vision.weights import ScanReport

    rep = ScanReport("x", "", 0)
    scan_pickle_bytes(pickle.dumps(Touch(), protocol=4), rep)
    assert not marker.exists(), "the scanner must read opcodes, not run them"
    assert "pathlib.Path.touch" in rep.denied  # the method call a malicious pickle would make


def test_cli_exit_code(tmp_path, capsys):
    ok = make_pt(tmp_path / "ok.pt", pickle.dumps([1], protocol=2))
    bad = make_pt(tmp_path / "bad.pt", pickle.dumps(_RunsACommand(), protocol=2))
    assert main([str(ok)]) == 0
    assert main([str(bad)]) == 1
    assert "DO NOT LOAD" in capsys.readouterr().out
