"""Static safety check for PyTorch `.pt` weight files, done BEFORE anything loads them.

A `.pt` file is a zip holding a Python pickle, and unpickling can run arbitrary code. This reads the pickle's
opcodes (never executing them) and lists every `module.name` it would import. It is default-deny: a legitimate
YOLO checkpoint imports a short, known list (tensor rebuild helpers, torch.nn layer classes, ultralytics layer
classes, OrderedDict, ...); anything not on the list is refused, and `os`, `subprocess`, `eval`, `open` and
friends are reported as DENIED.

    python -m loopool.vision.weights models/some-model/model.pt

This is a screen, not a proof: pickle is expressive, so only load weights from sources you have some reason
to trust, and prefer exporting to ONNX or safetensors once a model is chosen.
"""

from __future__ import annotations

import argparse
import hashlib
import pickletools
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

# DEFAULT-DENY. A pickle may only import names on this list; anything else is refused, because many names that
# look harmless can run code (torch._utils._import_dotted_name can fetch os.system, Path.write_text writes files).
ALLOWED_NAMES: dict[str, set[str]] = {
    "collections": {"OrderedDict", "defaultdict", "deque"},
    "torch": {
        "Size", "device", "FloatStorage", "HalfStorage", "LongStorage", "IntStorage", "DoubleStorage", "ShortStorage",
        "ByteStorage", "CharStorage", "BoolStorage", "BFloat16Storage", "float16", "float32", "float64", "bfloat16",
        "int8", "int16", "int32", "int64", "uint8", "bool",
    },
    "torch._utils": {"_rebuild_tensor_v2", "_rebuild_tensor", "_rebuild_parameter", "_rebuild_parameter_with_state"},
    "torch.nn.parameter": {"Parameter"},
    "numpy": {"ndarray", "dtype"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "_codecs": {"encode"},
    "copyreg": {"_reconstructor"},
    "pathlib": {"PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath"},
    "argparse": {"Namespace"},
    "datetime": {"datetime", "date", "timedelta", "timezone"},
    "ultralytics.utils": {"IterableSimpleNamespace", "SimpleClass"},
}  # fmt: skip
# Layer definitions: only CLASS constructors (a capitalised name) from these modules, never their functions.
CLASS_ONLY_MODULE_PREFIXES = ("torch.nn.modules.", "ultralytics.nn.modules.", "ultralytics.nn.tasks")
# Modules that mean "this pickle is trying to do something": reported as DENIED rather than merely unknown.
DENIED_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "ctypes", "importlib", "runpy", "pty", "io",
    "webbrowser", "urllib", "http", "requests", "pickle", "marshal", "code", "codeop", "multiprocessing",
    "threading", "asyncio", "tempfile", "operator", "platform", "pkgutil", "inspect", "zipimport", "sysconfig",
    "timeit", "cProfile", "profile", "ast", "types", "posixpath", "ntpath", "shlex", "glob", "fileinput",
    "_io", "_posixsubprocess", "_socket", "_ctypes", "_thread", "_winapi", "_pickle", "_operator", "_imp",
    "builtins", "__builtin__",
}  # fmt: skip
# builtins that ordinary pickles do use: building sets / ranges / slices.
SAFE_BUILTINS = {
    "set",
    "frozenset",
    "slice",
    "range",
    "bytearray",
    "complex",
    "dict",
    "list",
    "tuple",
    "int",
    "float",
    "str",
    "bool",
}

_STRING_OPS = {
    "SHORT_BINUNICODE",
    "BINUNICODE",
    "BINUNICODE8",
    "UNICODE",
    "SHORT_BINSTRING",
    "BINSTRING",
    "STRING",
}


@dataclass
class ScanReport:
    path: str
    sha256: str
    size: int
    imports: set[tuple[str, str]] = field(default_factory=set)
    denied: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    pickles_scanned: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.denied and not self.unknown and not self.problems and self.pickles_scanned > 0


def _classify(report: ScanReport, module: str, name: str) -> None:
    ref = f"{module}.{name}"
    root = module.split(".")[0]
    if module in ("builtins", "__builtin__"):
        if name not in SAFE_BUILTINS:
            report.denied.append(ref)
    elif (
        "." in name
    ):  # qualified attribute access (Path.write_text, ...) reaches methods: never legitimate in weights
        report.denied.append(ref)
    elif name in ALLOWED_NAMES.get(module, ()):
        pass
    elif module.startswith(CLASS_ONLY_MODULE_PREFIXES) and name[:1].isupper() and name.isidentifier():
        pass
    elif root in DENIED_MODULES:
        report.denied.append(ref)
    else:
        report.unknown.append(ref)


def scan_pickle_bytes(data: bytes, report: ScanReport) -> None:
    """Collect every GLOBAL / STACK_GLOBAL import in one pickle without running it."""
    memo: dict[int, str] = {}
    recent: list[str] = []  # the most recent string constants pushed (what STACK_GLOBAL will take)
    last_string: str | None = None
    for op, arg, _pos in pickletools.genops(data):
        n = op.name
        if n in _STRING_OPS:
            last_string = str(arg)
            recent = (recent + [last_string])[-2:]
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            value = memo.get(int(arg))
            if value is not None:
                last_string = value
                recent = (recent + [value])[-2:]
        elif n in ("MEMOIZE", "BINPUT", "LONG_BINPUT", "PUT"):
            if last_string is not None:
                memo[len(memo) if n == "MEMOIZE" else int(arg)] = last_string
        elif n in ("GLOBAL", "INST"):
            module, _, name = str(arg).replace("\n", " ").partition(" ")
            report.imports.add((module, name))
            _classify(report, module, name)
        elif n == "STACK_GLOBAL":
            if len(recent) == 2:
                report.imports.add((recent[0], recent[1]))
                _classify(report, recent[0], recent[1])
            else:
                report.problems.append("STACK_GLOBAL with an import that could not be resolved")
            recent = []


def scan_weights(path: str | Path) -> ScanReport:
    path = Path(path)
    raw = path.read_bytes()
    report = ScanReport(str(path), hashlib.sha256(raw).hexdigest(), len(raw))
    if not zipfile.is_zipfile(path):
        # Old-style raw pickle (or not a pickle at all): scan the whole file
        try:
            scan_pickle_bytes(raw, report)
            report.pickles_scanned = 1
        except Exception as e:  # noqa: BLE001 - any parse failure means "do not load"
            report.problems.append(f"not a readable pickle or zip: {e}")
        return report
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.filename.endswith(".pkl"):
                try:
                    scan_pickle_bytes(z.read(info), report)
                    report.pickles_scanned += 1
                except Exception as e:  # noqa: BLE001
                    report.problems.append(f"{info.filename}: unreadable pickle ({e})")
    if report.pickles_scanned == 0:
        report.problems.append("no pickle found inside the archive")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Statically scan a .pt weights file for unsafe imports. Never loads it."
    )
    ap.add_argument("weights", type=Path)
    args = ap.parse_args(argv)
    r = scan_weights(args.weights)
    print(f"{r.path}\n  size {r.size} bytes, sha256 {r.sha256}\n  pickles scanned: {r.pickles_scanned}")
    mods = sorted({m for m, _ in r.imports})
    print(f"  imports {len(r.imports)} names from {len(mods)} modules: {', '.join(mods)}")
    for label, items in (("DENIED", r.denied), ("UNKNOWN", r.unknown), ("PROBLEM", r.problems)):
        for i in sorted(set(items)):
            print(f"  {label}: {i}")
    print("  verdict:", "no unsafe imports found" if r.ok else "DO NOT LOAD")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
