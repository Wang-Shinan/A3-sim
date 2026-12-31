#!/usr/bin/env python3
"""Execute only the registered bounded RL protocol, with durable supervision."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "rl/src"))
SESSION = "roboloop-rl-baselines-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "rl/configs/baselines_v1.yaml"))
    parser.add_argument("--stage", choices=("gate", "train", "fleet", "collect", "learn",
                                            "evaluate", "all"), default="all")
    parser.add_argument("--arm", choices=("sac", "ppo", "fpo", "frozen_control"))
    parser.add_argument("--collector-index", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--coordinator", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    from roboloop.common import load_yaml

    config = load_yaml(config_path)
    if os.environ.get("_ROBOLOOP_RL_RUNTIME_SOURCED") != "1":
        snippet = ROOT / config["runtime_env"]
        command = "source " + shlex.quote(str(snippet)) + "\nexport _ROBOLOOP_RL_RUNTIME_SOURCED=1\nexec " + \
                  shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
        os.execvpe("bash", ["bash", "-c", command], dict(os.environ))
    if args.arm:
        if args.stage == "all":
            fleet = config["resources"].get("collector_processes", 1) > 1
            phases = ("evaluate",) if args.arm == "frozen_control" else \
                ("gate", "fleet" if fleet else "train", "evaluate")
            for phase in phases:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--config", str(config_path),
                                         "--stage", phase, "--arm", args.arm], cwd=ROOT)
                if result.returncode:
                    return result.returncode
            return 0
        from roboloop_rl.runtime.worker import execute
        return execute(config_path, args.arm, args.stage, collector_index=args.collector_index)
    if args.coordinator:
        from roboloop_rl.runtime.supervisor import coordinate
        return coordinate(config_path, args.stage)
    root = ROOT / config["output_root"]
    if subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0:
        print(f"Existing supervisor session {SESSION}; inspect {root / 'status.json'}. No duplicate launched.")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--config", str(config_path),
               "--stage", args.stage, "--coordinator"]
    shell = "cd " + shlex.quote(str(ROOT)) + "\n" + shlex.join(command) + " >> " + \
            shlex.quote(str(root / "coordinator.log")) + " 2>&1"
    subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, shell], check=True,
                   env=dict(os.environ))
    print(f"Durable supervisor launched in tmux {SESSION}; status: {root / 'status.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
