from __future__ import annotations

import argparse
import json
import os

from .common import ROOT, storage


def main(argv=None):
    p = argparse.ArgumentParser(prog="roboloop", description="REKI + A3 team training and evaluation")
    p.add_argument("--storage", help="Override ROBOLOOP_STORAGE (must precede subcommand)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Inspect dependencies, CUDA, render backend and artifacts")
    q = sub.add_parser("fetch", help="Download fixed public revisions and verify SHA256")
    q.add_argument("artifact", choices=["base", "processor", "data", "all"])
    q = sub.add_parser("import-existing", help="Verify and link artifacts from an earlier workspace")
    q.add_argument("--source", required=True)
    q = sub.add_parser("prepare-data", help="Build a train-only normalization view")
    q.add_argument("--raw")
    q.add_argument("--dataset", help="Comma-separated names from configs/data/datasets.json")
    q = sub.add_parser("import-resume", help="Copy/link a full native checkpoint into a NEW run")
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("package-checkpoint", help="Export deployment weights in hashed <=1GiB parts")
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--processor")
    q = sub.add_parser("restore-checkpoint", help="Verify and restore checkpoint parts")
    q.add_argument("--manifest", required=True)
    q.add_argument("--output", required=True)
    q = sub.add_parser("train", help="Fine-tune through the native REKI optimizer loop")
    q.add_argument("--config", default=str(ROOT / "configs/train/reki_a3_2000.yaml"))
    q.add_argument("--output")
    q.add_argument("--steps", type=int)
    q.add_argument("--dataset", help="Comma-separated names from configs/data/datasets.json")
    q.add_argument("--resume", action="store_true")
    q.add_argument("--init-checkpoint", help="Weight warm-start into a NEW run; does not restore optimizer")
    q.add_argument(
        "--gate-updates", type=int, help="Stop after N genuine optimizer updates, keeping a checkpoint"
    )
    for name in ("evaluate", "record", "sim-check"):
        q = sub.add_parser(name)
        q.add_argument("--checkpoint")
        q.add_argument("--config", default=str(ROOT / "configs/eval/basic20.yaml"))
        q.add_argument("--output", required=True)
        q.add_argument("--seeds", help="Comma separated; record defaults to 38000")
        q.add_argument("--max-steps", type=int)
    a = p.parse_args(argv)
    if a.storage:
        os.environ["ROBOLOOP_STORAGE"] = a.storage
    if a.command == "doctor":
        from .doctor import inspect

        result = inspect()
    elif a.command == "fetch":
        from .artifacts import fetch

        result = (
            [fetch(n) for n in ("processor", "base", "data")] if a.artifact == "all" else fetch(a.artifact)
        )
    elif a.command == "import-existing":
        from .artifacts import import_existing

        result = import_existing(a.source)
    elif a.command == "prepare-data":
        from .data import prepare, prepare_group

        if a.dataset:
            result = prepare_group([n.strip() for n in a.dataset.split(",") if n.strip()])
        else:
            result = prepare(a.raw)
    elif a.command == "import-resume":
        from .checkpoint_io import import_resume

        result = import_resume(a.checkpoint, a.output)
    elif a.command == "package-checkpoint":
        from .checkpoint_io import package_checkpoint

        result = package_checkpoint(a.checkpoint, a.output, a.processor)
    elif a.command == "restore-checkpoint":
        from .checkpoint_io import restore_checkpoint

        result = restore_checkpoint(a.manifest, a.output)
    elif a.command == "train":
        from .training import run

        if a.gate_updates is not None and a.gate_updates <= 0:
            p.error("--gate-updates must be positive")
        result = run(
            a.config, a.output, a.steps, a.resume, a.init_checkpoint, a.gate_updates, a.dataset
        )
    else:
        from .evaluation import run

        seeds = list(map(int, a.seeds.split(","))) if a.seeds else None
        if a.command == "record" and seeds is None:
            seeds = [38000]
        if a.command == "sim-check":
            seeds = seeds or [37000]
        result = run(
            a.checkpoint or storage() / "checkpoints/reki_a3_step2000",
            a.output,
            a.config,
            seeds,
            a.max_steps or (20 if a.command == "sim-check" else None),
            record=a.command in ("record", "sim-check"),
            hold=a.command == "sim-check",
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
