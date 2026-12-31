"""Transfer deployable checkpoints outside Git history using hashed 1GiB parts."""

from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile
from pathlib import Path

from .artifacts import verify_checkpoint
from .common import link_file, read_json, sha256, write_json


def import_resume(checkpoint, output):
    from .training import require_full_resume

    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    step = require_full_resume(checkpoint)
    dest = output / f"checkpoint-{step}"
    if dest.exists() or (output / "run.json").exists():
        raise ValueError("Import resume into a NEW run directory")
    dest.mkdir(parents=True)
    for p in checkpoint.iterdir():
        if p.is_file():
            link_file(p, dest / p.name)
    write_json(
        output / "resume_import.json",
        dict(
            source=str(checkpoint),
            step=step,
            weight_sha256=sha256(dest / "model.safetensors"),
            original_run_unchanged=True,
        ),
    )
    return dict(output=str(output), resume_step=step)


class SplitWriter:
    def __init__(self, folder, size):
        self.folder, self.size = folder, size
        self.stream = None
        self.current = 0
        self.index = 0
        self.sha = hashlib.sha256()
        self.total = 0
        self.parts = []

    def write(self, data):
        n = len(data)
        self.sha.update(data)
        self.total += n
        while data:
            if self.stream is None:
                p = self.folder / f"checkpoint.tar.part{self.index:03}"
                self.stream = p.open("xb")
                self.parts.append(p)
                self.index += 1
                self.current = 0
            block = data[: self.size - self.current]
            self.stream.write(block)
            data = data[len(block) :]
            self.current += len(block)
            if self.current == self.size:
                self.stream.close()
                self.stream = None
        return n

    def close(self):
        if self.stream is not None:
            self.stream.close()


def package_checkpoint(checkpoint, output, processor=None, part_mib=1024):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    receipt = verify_checkpoint(checkpoint)
    if output.exists() and list(output.iterdir()):
        raise ValueError("Choose an empty/new package directory")
    output.mkdir(parents=True, exist_ok=True)
    part_bytes = int(part_mib * 2**20)
    if part_bytes <= 0:
        raise ValueError("Part size must be positive")
    writer = SplitWriter(output, part_bytes)
    try:
        with tarfile.open(fileobj=writer, mode="w|") as archive:
            for p in sorted(checkpoint.iterdir()):
                if p.is_file() and p.suffix not in (".bin", ".pkl"):
                    archive.add(p, arcname=p.name, recursive=False)
            if processor:
                for p in sorted(Path(processor).iterdir()):
                    if p.is_file() and p.suffix in (".json", ".txt", ".jinja"):
                        archive.add(p, arcname="processor/" + p.name, recursive=False)
    finally:
        writer.close()
    result = dict(
        format="roboloop-tar-parts-v1",
        checkpoint=receipt,
        total_bytes=writer.total,
        archive_sha256=writer.sha.hexdigest(),
        files=[dict(name=p.name, size=p.stat().st_size, sha256=sha256(p)) for p in writer.parts],
        optimizer_included=False,
        model_origin="kyutai/reki-2b-libero",
        model_license="cc-by-nc-sa-4.0",
    )
    write_json(output / "checkpoint_manifest.json", result)
    return result


def restore_checkpoint(manifest, output):
    from .artifacts import verify_files

    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    info = read_json(manifest)
    if info["format"] != "roboloop-tar-parts-v1":
        raise ValueError("Unknown checkpoint archive format")
    verify_files(manifest.parent, info["files"])
    if output.exists() and list(output.iterdir()):
        raise ValueError("Restore into an empty/new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=output.parent, suffix=".roboloop.tar")
    try:
        h = hashlib.sha256()
        with os.fdopen(fd, "wb") as dest:
            for part in info["files"]:
                with (manifest.parent / part["name"]).open("rb") as src:
                    while block := src.read(8 * 2**20):
                        h.update(block)
                        dest.write(block)
        if h.hexdigest() != info["archive_sha256"]:
            raise ValueError("Assembled archive SHA mismatch")
        with tarfile.open(filename, "r") as archive:
            archive.extractall(output, filter="data")
        receipt = verify_checkpoint(output)
        if receipt != info["checkpoint"]:
            raise ValueError("Restored model does not match the archive manifest")
        return dict(output=str(output), **receipt)
    finally:
        os.unlink(filename)
