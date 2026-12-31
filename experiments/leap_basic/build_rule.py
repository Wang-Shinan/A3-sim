"""Kernel-check the pilot specification and export its entire finite decision table."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lean", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = Path(__file__).with_name("Carry.lean")
    version = subprocess.check_output([args.lean, "--version"], text=True).strip()
    log = subprocess.check_output([args.lean, "--run", spec], text=True)
    rows = [int(line.split()[1]) for line in log.splitlines() if line.startswith("ROW ")]
    assert len(rows) == 24 and set(rows) == {0, 1, 2}
    for theorem in ("admittedCarry", "reopenAtSource", "otherMotions"):
        assert f"Carry.{theorem}" in log
    assert "sorry" not in log and "warning:" not in log
    card = {"version": version, "rule_sha256": sha(spec), "rows": rows, "kernel_output": log}
    args.output.write_text(json.dumps(card, indent=2) + "\n")
    print(version, f"{len(rows)} decisions", args.output)


if __name__ == "__main__":
    main()
