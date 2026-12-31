"""Select complete, strictly successful episodes for the LoRA branch only."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from roboloop.common import read_json, sha256


def successful_lora_indices(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if not row.get("_capture_path"):
            raise ValueError("Success-only LoRA requires episode capture provenance")
        groups[Path(row["_capture_path"]).resolve()].append(index)
    selected = []
    for capture, indices in groups.items():
        manifest = read_json(capture / "capture_manifest.json")
        metadata_path = capture / "metadata.json"
        if sha256(metadata_path) != manifest["metadata_sha256"]:
            raise ValueError("LoRA episode metadata hash mismatch")
        metadata = read_json(metadata_path)
        if metadata["split"] not in ("training", "smoke"):
            raise ValueError("Evaluation episodes cannot enter LoRA training")
        if not manifest["completed"] or manifest["outcome"] != "strict_success":
            continue
        transitions_path = capture / "transitions.jsonl"
        if sha256(transitions_path) != manifest["transitions_sha256"]:
            raise ValueError("LoRA episode transition hash mismatch")
        transitions = [line for line in transitions_path.read_text().splitlines() if line]
        final = json.loads(transitions[-1])
        if not (
            final["strict_success"] is True
            and final["cookies_in_target"] == 10
            and final["cookies_in_source"] == 70
            and not final["safety_reason"]
            and final["task_terminal"] is True
            and not final["collector_cut"]
        ):
            raise ValueError("LoRA success label differs from final task state")
        episode_rows = [rows[index] for index in indices]
        if (
            len(transitions) != manifest["env_steps"]
            or sum(int(row["n"]) for row in episode_rows) != manifest["env_steps"]
            or sorted(int(row["_decision_index"]) for row in episode_rows)
            != list(range(len(episode_rows)))
        ):
            raise ValueError("Success-only LoRA requires the complete episode")
        selected.extend(indices)
    return sorted(selected)
