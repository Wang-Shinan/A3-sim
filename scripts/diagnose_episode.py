"""CPU-only entry point for immutable A3 trace diagnostics."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roboloop.episode_diagnostics import main  # noqa: E402
from roboloop.episode_final_state import write_final_state_diagnostics  # noqa: E402


def _final_state_main(argv):
    parser = argparse.ArgumentParser(
        prog="diagnose_episode.py final-state", description="Classify A3 2x5 cookies by their final masks and slots."
    )
    parser.add_argument("traces", type=Path, help="trace.jsonl or diagnostics directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--check-calibration", action="store_true",
        help="Check six-modes 2x5-basic traces against the run's archived per-episode scores",
    )
    args = parser.parse_args(argv)
    try:
        report = write_final_state_diagnostics(args.traces, args.output, check_calibration=args.check_calibration)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"final-state diagnosis failed: {exc}\n")
    gate = report.get("g0_final_state")
    printable = {"aggregate": report["aggregate"]}
    if gate is not None:
        printable["g0_final_state"] = {key: gate[key] for key in ("passed", "checks")}
    print(json.dumps(printable, indent=2))
    return 2 if gate is not None and not gate["passed"] else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["final-state"]:
        raise SystemExit(_final_state_main(args[1:]))
    if args in (["-h"], ["--help"]):
        print("For final-state diagnostics: diagnose_episode.py final-state --help\n")
    raise SystemExit(main(args))
