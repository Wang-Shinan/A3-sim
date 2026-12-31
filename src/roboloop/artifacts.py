from __future__ import annotations

import shutil
from pathlib import Path

from .common import ROOT, link_file, load_yaml, process_lock, read_json, sha256, storage, write_json


def verify_files(root, files):
    root = Path(root)
    for f in files:
        path = root / f["name"]
        if not path.is_file() or path.stat().st_size != f["size"]:
            raise ValueError(f"Missing or wrong size: {path}")
        if sha256(path) != f["sha256"]:
            raise ValueError(f"SHA256 mismatch: {path}")


def fetch(name):
    from huggingface_hub import hf_hub_download

    manifest = read_json(ROOT / "manifests/artifacts.json")[name]
    dest = storage() / manifest["directory"]
    for f in manifest["files"]:
        path = dest / f["name"]
        if path.exists() and path.stat().st_size == f["size"] and sha256(path) == f["sha256"]:
            continue
        hf_hub_download(
            repo_id=manifest["repo"],
            repo_type=manifest["repo_type"],
            revision=manifest["revision"],
            filename=f["name"],
            local_dir=dest,
        )
    verify_files(dest, manifest["files"])
    write_json(dest / "roboloop_verified.json", manifest)
    return dict(artifact=name, path=str(dest), verified=True)


def import_existing(source, include_checkpoints=True):
    source = Path(source).expanduser().resolve()
    manifest = read_json(ROOT / "manifests/artifacts.json")
    mappings = {
        "base": source / "models/reki-libero",
        "data": source / "datasets/a3-public-100",
        "processor": source / "support/qwen-config",
    }
    result = {}
    for name, origin in mappings.items():
        verify_files(origin, manifest[name]["files"])
        dest = storage() / manifest[name]["directory"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(origin, target_is_directory=True)
        elif dest.resolve() != origin:
            raise ValueError(f"Already points to a different artifact: {dest}")
        result[name] = str(dest)
    if include_checkpoints:
        for step in (2000, 4000, 6000):
            cp = source / f"permanent_weights/REKI/step{step}"
            if not cp.exists():
                continue
            verify_checkpoint(cp)
            target = storage() / f"checkpoints/reki_a3_step{step}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(cp, target_is_directory=True)
            result[f"step{step}"] = str(target)
    write_json(storage() / "import_receipt.json", result)
    return result


def verify_checkpoint(path):
    path = Path(path)
    for name in ("model.safetensors", "train_config.yaml", "reki_inference.json", "reki_stats.safetensors"):
        if not (path / name).is_file():
            raise ValueError(f"Incomplete deployable checkpoint: {path / name}")
    manifest = read_json(path / "verified.json") if (path / "verified.json").exists() else None
    sha = sha256(path / "model.safetensors")
    if manifest and manifest["sha256"] != sha:
        raise ValueError("Checkpoint weight hash mismatch")
    spec = read_json(path / "reki_inference.json")
    from .data import dataset_registry

    if spec["dataset"] not in dataset_registry() or spec["state_dim"] != 8 or spec["action_dim"] != 8:
        raise ValueError("Checkpoint must be adapted to A3 8D; public LIBERO weights are training init only")
    return dict(sha256=sha, step=read_json(path / "training_state.json")["step"])


def runtime_checkpoint(path):
    """Relocate configuration without changing the source checkpoint or weight bytes."""
    import hashlib

    import yaml

    path = Path(path).resolve()
    receipt = verify_checkpoint(path)
    processor = path / "processor"
    if not processor.exists():
        processor = storage() / "support/qwen-config"
    if not (processor / "config.json").exists():
        raise ValueError("Run roboloop fetch processor first")
    key = hashlib.sha256((str(path) + str(processor.resolve())).encode()).hexdigest()[:12]
    target = storage() / "runtime" / (receipt["sha256"][:12] + "-" + key)
    target.mkdir(parents=True, exist_ok=True)
    with process_lock(target / ".stage.lock"):
        if (target / "relocation.json").exists():
            return target, receipt
        for p in path.iterdir():
            if p.is_file() and p.suffix not in (".bin", ".pkl"):
                if p.name == "model.safetensors":
                    link_file(p, target / p.name)
                else:
                    shutil.copy2(p, target / p.name)
        cfg = load_yaml(path / "train_config.yaml")
        cfg["vlm_model_id"] = str(processor.resolve())
        (target / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        if (target / "config.json").exists():
            config = read_json(target / "config.json")
            config["vlm_model_id"] = str(processor.resolve())
            write_json(target / "config.json", config)
        write_json(
            target / "relocation.json",
            dict(source=str(path), weight_sha256=receipt["sha256"], processor=str(processor.resolve())),
        )
    return target, receipt


def preserve_checkpoint(checkpoint, permanent, step):
    """Keep every 2000-step deployment snapshot; never prune permanent/ or model weights."""
    checkpoint, permanent = Path(checkpoint), Path(permanent)
    receipt = verify_checkpoint(checkpoint)
    if step % 2000:
        return None
    dest = permanent / f"step{step}"
    if (dest / "verified.json").exists():
        if read_json(dest / "verified.json")["sha256"] != receipt["sha256"]:
            raise ValueError(f"Refusing to overwrite different permanent weights: {dest}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for p in checkpoint.iterdir():
        if p.is_file() and p.name not in ("optimizer.bin", "scheduler.bin") and p.suffix != ".pkl":
            link_file(p, dest / p.name)
    write_json(
        dest / "verified.json", dict(model="REKI", step=step, sha256=receipt["sha256"], permanent=True)
    )
    return dest
