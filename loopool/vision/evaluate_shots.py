"""Run the whole shot pipeline over a recording's cached detections, print the shots, and score them against a
ground-truth events file.

    python -m loopool.vision.evaluate_shots test_videos/demo.detections.json.gz \
        --calibration test_videos/demo.calibration.json --events test_videos/demo.events.json \
        --out out/shots_demo.json

The events file (see test_videos/demo.events.json) lists the real shots in order: when the cue ball was struck,
which ball it hit first, which balls were potted and into which pocket. A found shot matches a real one when
their start times are within `tolerance.start_s`. The score reports shots found / missed / extra, and for the
matched ones whether the potted numbers, the pockets, the first contact and the scratch flag agree.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .calibration import Calibration
from .detections import FrameDetections, load_detections
from .geometry import POCKET_NAMES
from .shotrecord import ShotRecord
from .shots import ShotPipeline
from .tracker import GatedTracker


def run_shots(frames: list[FrameDetections], cal: Calibration, **tracker_kw) -> ShotPipeline:
    pipe = ShotPipeline(GatedTracker(cal.table, **tracker_kw))
    for f in frames:
        pipe.update(f.t, f.detections)
    pipe.flush()
    return pipe


@dataclass
class ShotScore:
    truth_shots: int
    found_shots: int
    matched: int = 0
    missed: list[float] = field(default_factory=list)  # start times of real shots not found
    extra: list[float] = field(default_factory=list)  # start times of found shots that are not real
    potted_ok: int = 0
    potted_total: int = 0
    pockets_ok: int = 0
    pockets_total: int = 0
    first_contact_ok: int = 0
    first_contact_total: int = 0
    scratch_ok: int = 0
    counts_ok: int = 0
    counts_total: int = 0
    start_error_s: list[float] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def load_events(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def score_shots(shots: list[ShotRecord], truth: dict) -> ShotScore:
    tol = truth.get("tolerance", {}).get("start_s", 0.6)
    real = truth["shots"]
    sc = ShotScore(len(real), len(shots))
    used: set[int] = set()
    for r in real:
        cands = [
            (abs(s.start_t - r["start_s"]), k) for k, s in enumerate(shots) if k not in used and abs(s.start_t - r["start_s"]) <= tol
        ]  # fmt: skip
        if not cands:
            sc.missed.append(r["start_s"])
            continue
        err, k = min(cands)
        used.add(k)
        s = shots[k]
        sc.matched += 1
        sc.start_error_s.append(err)
        # potted balls: compare as multisets of numbers (None = could not tell, never equal to a real number)
        got = sorted(p.identity if p.identity is not None else -1 for p in s.potted)
        want = sorted(r.get("potted", []))
        sc.potted_total += 1
        if got == want:
            sc.potted_ok += 1
        else:
            sc.mismatches.append(f"shot at {r['start_s']}s: potted {got} != {want}")
        for ball, pocket in (r.get("pockets") or {}).items():
            sc.pockets_total += 1
            pot = next((p for p in s.potted if p.identity == int(ball)), None)
            if pot is not None and pot.pocket == pocket:
                sc.pockets_ok += 1
            else:
                sc.mismatches.append(
                    f"shot at {r['start_s']}s: ball {ball} pocket {None if pot is None else pot.pocket} != {pocket} ({POCKET_NAMES[pocket]})"
                )
        if "first_contact" in r and r["first_contact"] != "unchecked":
            sc.first_contact_total += 1
            fc = s.first_contact.identity if s.first_contact else None
            if fc == r["first_contact"]:
                sc.first_contact_ok += 1
            else:
                sc.mismatches.append(f"shot at {r['start_s']}s: first contact {fc} != {r['first_contact']}")
        if "balls_before" in r and "balls_after" in r:
            sc.counts_total += 1
            if (s.balls_before, s.balls_after) == (r["balls_before"], r["balls_after"]):
                sc.counts_ok += 1
            else:
                sc.mismatches.append(
                    f"shot at {r['start_s']}s: balls {s.balls_before}->{s.balls_after} != {r['balls_before']}->{r['balls_after']}"
                )
        if s.scratch == bool(r.get("scratch", False)):
            sc.scratch_ok += 1
        else:
            sc.mismatches.append(f"shot at {r['start_s']}s: scratch {s.scratch} != {r.get('scratch', False)}")
    sc.extra = [s.start_t for k, s in enumerate(shots) if k not in used]
    return sc


def describe(s: ShotRecord) -> str:
    fc = s.first_contact
    pots = ", ".join(
        f"{p.identity if p.identity is not None else '?'}->{POCKET_NAMES[p.pocket] if p.pocket is not None else '?'}"
        for p in s.potted
    )
    hit = (
        "nothing"
        if fc is None
        else f"{fc.identity if fc.identity is not None else '?'} ({fc.confidence:.2f})"
    )
    speed = "?" if s.cue_launch_speed is None else f"{s.cue_launch_speed:.0f}"
    spin = "" if s.spin.label == "unknown" else f" spin~{s.spin.label} {s.spin.confidence:.2f}"
    return (
        f"#{s.shot_id:<2} {s.start_t:7.2f}s  cue {speed:>5} cm/s  hit {hit:<11} "
        f"potted [{pots}]{'  SCRATCH' if s.scratch else ''}  cushions {len(s.cushions)}"
        f"{'  NO-RAIL' if s.no_rail else ''}{spin}  balls {s.balls_before}->{s.balls_after}  conf {s.confidence:.2f}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path, help="detections cache (python -m loopool.vision.detections)")
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--events", type=Path, help="ground-truth events file to score against")
    ap.add_argument("--out", type=Path, help="write the shots as JSON here")
    args = ap.parse_args(argv)
    try:
        cal = Calibration.load(args.calibration)
        frames, _ = load_detections(args.cache)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    pipe = run_shots(frames, cal)
    for s in pipe.shots:
        print(describe(s))
        for n in s.notes:
            print(f"      note: {n}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([s.to_dict() for s in pipe.shots]))
        print(f"wrote {args.out}")
    if args.events:
        sc = score_shots(pipe.shots, load_events(args.events))
        print(json.dumps(sc.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
