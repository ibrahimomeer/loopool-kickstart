"""Per-table vision config kept as small JSON files under the data directory.

    data/calibration/T1.json   the four corners + table size   (Phase 1)
    data/source/T1.json        where the table's picture comes from

Phase 5b moves these into the SQLite `tables` row; the interface stays the same.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .calibration import Calibration, write_json
from .source import SourceSpec

_TABLE_ID = re.compile(r"^[A-Za-z0-9_-]{1,16}$")


def normalise_table_id(table_id: str) -> str:
    if not _TABLE_ID.match(table_id or ""):
        raise ValueError(f"bad table id {table_id!r}")
    return table_id.upper()


class TableStore:
    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir)

    def _path(self, kind: str, table_id: str) -> Path:
        return self.root / kind / f"{normalise_table_id(table_id)}.json"

    def load_calibration(self, table_id: str) -> Calibration | None:
        p = self._path("calibration", table_id)
        return Calibration.load(p) if p.is_file() else None

    def save_calibration(self, table_id: str, cal: Calibration) -> None:
        cal.save(self._path("calibration", table_id))

    def load_source(self, table_id: str) -> SourceSpec | None:
        p = self._path("source", table_id)
        return SourceSpec.from_dict(json.loads(p.read_text())) if p.is_file() else None

    def save_source(self, table_id: str, spec: SourceSpec) -> None:
        write_json(self._path("source", table_id), spec.to_dict())
