"""DINO REKI 66k course policy. Import before transformers in a fresh process."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RECEIPT = "df8c7f3f65601aafe168dbd9cbd48781317ac818d8e68429c3252c393af52e65"


def verify():
    def check(path, expected):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch: {path}")

    record = ROOT / "complete.json"
    check(record, RECEIPT)
    data = json.loads(record.read_bytes())
    check(ROOT / "runs/depth/train/deploy.py", data["deployment_sha256"])
    for name in ("action_ema", "adapter_ema"):
        check(ROOT / f"{name}.safetensors", data[name + "_sha256"])
    for name, digest in data["base_files"].items():
        check(ROOT / "models/dyouwang/reki-a3-course-bc-60k" / name, digest)
    check(ROOT / "models/dinov3_vits16_timm_3bf4720/model.safetensors", data["dino_sha256"])
    cache = ROOT / "hub/models--Qwen--Qwen3.5-2B"
    rev = (cache / "refs/main").read_text().strip()
    if rev != "15852e8c16360a2fea060d615a32b45270f8a8fc":
        raise ValueError("Unexpected tokenizer revision")
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        json.loads((cache / "snapshots" / rev / filename).read_bytes())


def load_policy():
    if not __debug__:
        raise RuntimeError("Run without -O to retain the original policy checks")
    verify()
    os.environ.update(HF_HUB_CACHE=str(ROOT / "hub"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path[:0] = [str(ROOT.parent / p) for p in ("src", "deps/adapter", "deps/reki")]
    from .runs.depth.train.deploy import build_policy

    return build_policy(ROOT)


def make_policy():
    """A3 factory. Select one GPU by UUID before launching the simulator."""
    driver = load_policy()
    from reki_course_policy import select_egl_device

    select_egl_device()
    return driver
