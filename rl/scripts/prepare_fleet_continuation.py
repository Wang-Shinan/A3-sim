"""Preserve checkpoint lineage and recover only unconsumed, durable decision chunks."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from roboloop_rl.runtime.protocol import atomic_torch_save, initialize_protocol

from roboloop.common import load_yaml, read_json, sha256, write_json

RESOURCE_CHANGES = (
    "egl_selector_script", "monitor_interval_seconds",
    "collector_environment_process", "renderer_rpc_timeout_seconds",
    "collector_no_progress_timeout_seconds", "learner_no_progress_timeout_seconds",
    "worker_startup_grace_seconds", "worker_stop_grace_seconds",
)
ROW_KEYS = (
    "feature", "next_feature", "pre_tanh", "log_prob", "value", "next_value",
    "reward", "discount", "terminal", "chain_continues", "combo_context",
    "intervention_gate", "entropy_coefficient", "context", "register_snapshot",
    "state", "native_action", "n", "noise", "times", "old_cfm", "split",
    "_archive_path", "_capture_path", "_decision_index",
    "policy_snapshot_path", "policy_version",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    if isinstance(value, torch.Tensor):
        require(bool(torch.isfinite(value).all()), "Nonfinite archived tensor")
    elif isinstance(value, np.ndarray):
        require(bool(np.isfinite(value).all()), "Nonfinite archived array")
    elif isinstance(value, (float, np.floating)):
        require(math.isfinite(float(value)), "Nonfinite archived scalar")
    elif isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite(child)


def state_digest(value):
    """Fingerprint tensor/RNG/optimizer content independently of torch.save packing."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(repr(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def check_config(parent, current):
    normalized = copy.deepcopy(current)
    normalized.pop("continuation", None)
    for name in ("experiment_id", "purpose", "output_root"):
        normalized[name] = parent[name]
    for name in RESOURCE_CHANGES:
        normalized["resources"].pop(name, None)
        if name in parent["resources"]:
            normalized["resources"][name] = parent["resources"][name]
    require(normalized == parent, "Continuation changes a non-allowlisted protocol field")
    require(not current.get("initial_policy"), "Continuation must not warm-start actor only")


def check_policy(path, identity):
    manifest = read_json(path / "identity.json")
    require(manifest["sha256"] == identity, "Archived behavior policy identity mismatch")
    expected = hashlib.sha256(
        json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    require(expected == identity, "Archived behavior manifest digest mismatch")
    actual_files = {str(p.relative_to(path)) for p in path.rglob("*")
                    if p.is_file() and p.name != "identity.json"}
    require(actual_files == set(manifest["files"]), "Behavior policy file set changed")
    for name, expected_hash in manifest["files"].items():
        require(sha256(path / name) == expected_hash, f"Behavior policy changed: {name}")


def read_pending(parent, index, spec, config):
    capture = parent / f"fleet/c{index}/trajectories/training" / spec["attempt"]
    require(not (capture / "capture_manifest.json").exists(),
            "Recovery input is not an unfinalized attempt")
    metadata = read_json(capture / "metadata.json")
    archive = Path(metadata["decisions_path"])
    require(archive.resolve() == (parent / f"fleet/c{index}/decisions"
                                  / spec["attempt"]).resolve(), "Unexpected decision root")
    raw = (archive / "decisions.jsonl").read_bytes()
    require(raw.endswith(b"\n"), "Truncated decision index")
    entries = [json.loads(line) for line in raw.splitlines()]
    require(len(entries) == spec["decisions"], "Unexpected recovery decision count")
    expected_files = {f"decision_{i:06d}.pt" for i in range(len(entries))}
    require({p.name for p in archive.glob("decision_*.pt")} == expected_files,
            "Unindexed or missing archived decisions")
    require(not list(archive.glob("*.tmp")), "Uncommitted decision tensor remains")
    rows, checked_policies = [], {}
    for i, entry in enumerate(entries):
        path = archive / f"decision_{i:06d}.pt"
        require(entry["decision_index"] == i and entry["file"] == path.name,
                "Noncontiguous decision index")
        require(sha256(path) == entry["sha256"], "Pending decision hash mismatch")
        row = torch.load(path, map_location="cpu", weights_only=False)
        require(all(key in row for key in ROW_KEYS), "Incomplete behavior/CFM archive")
        require(row["n"] == entry["n"] and 1 <= row["n"] <= 20, "Invalid chunk length")
        require(row["split"] == "training" and not row["terminal"]
                and row["chain_continues"] and not row["collector_cut"],
                "Expected a live, nonterminal training prefix")
        require(Path(row["_archive_path"]).resolve() == path.resolve()
                and Path(row["_capture_path"]).resolve() == capture.resolve()
                and row["_decision_index"] == i, "Decision provenance mismatch")
        require(math.isclose(float(row["discount"]),
                             config["reward"]["frame_discount"] ** row["n"],
                             rel_tol=1e-7), "Incorrect physical-step discount")
        require(tuple(np.shape(row["feature"])) == (2217,)
                and tuple(np.shape(row["next_feature"])) == (2217,),
                "Missing real bootstrap successor features")
        require(tuple(row["native_action"].shape) == (1, 20, 32)
                and not torch.count_nonzero(row["native_action"][..., 8:]),
                "Native action contract changed")
        finite(row)
        policy = Path(row["policy_snapshot_path"])
        if str(policy) not in checked_policies:
            require(policy.resolve().is_relative_to((parent / "policy_snapshots").resolve()),
                    "Behavior policy is outside the parent run")
            check_policy(policy, row["policy_version"])
            checked_policies[str(policy)] = row["policy_version"]
        require(checked_policies[str(policy)] == row["policy_version"],
                "Behavior identity changed within a fixed policy path")
        rows.append(row)
    require(sum(row["n"] for row in rows) == spec["env_steps"], "Recovery step sum mismatch")
    require(metadata["scene_seed"] == int(spec["attempt"].split("_")[0]),
            "Recovery scene identity mismatch")
    return capture, archive, entries, rows


def recover_receipt(base, index, spec, capture, archive, entries, rows):
    destination = base / "recovery_inputs" / f"c{index}_{spec['attempt']}"
    decisions, capture_link = destination / "decisions", destination / "capture"
    decisions.mkdir(parents=True, exist_ok=False)
    capture_link.mkdir()
    manifest = dict(
        schema_version=1, record_kind="decision_only_recovery", completed=False,
        outcome="infrastructure_partial_prefix", contains_rgb=False,
        training_eligible=True, source_capture_path=str(capture.resolve()),
        source_decisions_path=str(archive.resolve()),
        source_records_sha256=sha256(archive / "decisions.jsonl"),
        recovered_env_steps=spec["env_steps"],
        note="Not a complete episode or an expert demonstration; original RGB remains partial.",
    )
    write_json(capture_link / "capture_manifest.json", manifest)
    recovered = []
    for i, (row, source) in enumerate(zip(rows, entries, strict=True)):
        path = decisions / f"decision_{i:06d}.pt"
        row = copy.deepcopy(row)
        row.update(_archive_path=str(path.resolve()),
                   _capture_path=str(capture_link.resolve()),
                   recovery_source=dict(path=str((archive / source["file"]).resolve()),
                                        sha256=source["sha256"]))
        if i == len(rows) - 1:
            # Interrupt the GAE chain, but retain the genuine nonterminal bootstrap.
            row.update(chain_continues=False, collector_cut=True)
        atomic_torch_save(row, path)
        recovered.append(dict(decision_index=i, file=path.name,
                              sha256=sha256(path), n=row["n"]))
    with (decisions / "decisions.jsonl").open("x") as stream:
        stream.write("".join(json.dumps(item) + "\n" for item in recovered))
    write_json(decisions / "manifest.json",
               dict(decisions=recovered, records_sha256=sha256(decisions / "decisions.jsonl"),
                    recovery_source_records_sha256=manifest["source_records_sha256"]))
    receipt = dict(
        collector_index=index, seq=spec["completed_episodes"], attempt=spec["attempt"],
        decisions_dir=str(decisions.resolve()),
        decisions_manifest_sha256=sha256(decisions / "manifest.json"),
        capture_manifest_sha256=sha256(capture_link / "capture_manifest.json"),
        env_steps=spec["env_steps"], decisions=len(rows), terminal=False, collector_cut=True,
        policy_version=rows[-1]["policy_version"], scene_seed=int(spec["attempt"].split("_")[0]),
        finished_at=time.time(), partial_recovery=True, never_a_completed_expert_episode=True,
    )
    name = f"c{index}_e{receipt['seq']:05d}_{receipt['attempt']}_recovered.json"
    write_json(base / "fleet/inbox" / name, receipt)
    return name, receipt


def reconstruct_sampler_rng(seed, previous_decisions, rows, draws):
    """Replay the inspected unconditional RNG calls, checking every pending CFM draw."""
    generator = torch.Generator(device="cpu").manual_seed(seed + 1001)
    cfm_generator = torch.Generator(device="cpu").manual_seed(seed + 2001)
    total = previous_decisions + len(rows)
    for index in range(total):
        torch.rand((1,), generator=generator)
        torch.randn((1, 8), generator=generator)
        noise = torch.randn(draws, 20, 8, generator=cfm_generator, dtype=torch.float32)
        times = torch.rand(draws, generator=cfm_generator)
        if index >= previous_decisions:
            row = rows[index - previous_decisions]
            expected_noise = torch.zeros(draws, 20, 32, dtype=row["noise"].dtype)
            expected_noise[..., :8] = noise.to(expected_noise.dtype)
            require(torch.equal(expected_noise, row["noise"])
                    and torch.equal(times, row["times"]),
                    "Archived CFM draws do not match reconstructed private RNG cursor")
    # Both captured stacks are inside env.step: the next act already consumed
    # its random draws, but no CFM record was committed for that blocked chunk.
    torch.rand((1,), generator=generator)
    torch.randn((1, 8), generator=generator)
    return dict(generator=generator.get_state(), cfm_generator=cfm_generator.get_state(),
                archived_behavior_calls=total, unarchived_behavior_calls=1,
                source_behavior_calls=total + 1, source_cfm_calls=total)


def prepare(config_path):
    config = load_yaml(config_path)
    spec = config["continuation"]
    parent, checkpoint = Path(spec["parent_base"]), Path(spec["parent_checkpoint"])
    parent_root = parent.parents[1]
    parent_config = load_yaml(parent_root / "protocol.yaml")
    check_config(parent_config, config)
    reference = read_json(parent / "latest_checkpoint.json")
    require(Path(reference["path"]).resolve() == checkpoint.resolve(), "Parent checkpoint moved")
    require(sha256(checkpoint / "receipt.json") == reference["receipt_sha256"],
            "Parent checkpoint receipt hash mismatch")
    receipt = read_json(checkpoint / "receipt.json")
    require(sha256(checkpoint / "state.pt") == receipt["state_sha256"]
            == spec["parent_state_sha256"], "Parent state hash mismatch")
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=False)
    require(sha256(parent_root / "protocol.yaml") == state["protocol_sha256"]
            == receipt["protocol_sha256"], "Parent protocol mismatch")
    require(sha256(parent_root / "source_snapshot/manifest.json") == state["source_sha256"]
            == receipt["source_sha256"], "Parent source manifest mismatch")
    require(state["learner"]["config"] == parent_config, "Parent learner config mismatch")
    require(state["progress"]["env_steps"] == spec["parent_env_steps"]
            and state["episode_boundary_resumable"] and not state["budget_exhausted"],
            "Parent is not the requested resumable checkpoint")
    require(not state["learner"]["rollout"], "Parent has additional unconsumed rollout state")
    original_receipts = {p.name: p for p in (parent / "fleet/inbox").glob("c*_e*.json")}
    require(set(original_receipts) == set(state["progress"]["ingested"]),
            "Unexpected consumed/pending parent receipt set")
    require(sum(read_json(p)["env_steps"] for p in original_receipts.values())
            == spec["parent_env_steps"], "Parent receipt step ledger mismatch")
    pending = [read_pending(parent, i, item, config)
               for i, item in enumerate(spec["collectors"])]
    parent_environment = read_json(parent_root / "environment.json")
    require(parent_environment["packages"]["torch"] == importlib.metadata.version("torch"),
            "Cannot reconstruct sampling RNG across a changed PyTorch version")
    rng_manifest_path = Path(spec["collector_rng_manifest"])
    require(sha256(rng_manifest_path) == spec["collector_rng_manifest_sha256"],
            "Frozen collector RNG manifest changed")
    rng_manifest = read_json(rng_manifest_path)
    require(rng_manifest["parent_state_sha256"] == receipt["state_sha256"]
            and rng_manifest["torch_version"] == importlib.metadata.version("torch")
            and rng_manifest["seed"] == int(config["learner_seeds"][0]),
            "Frozen sampler provenance differs from parent/runtime")
    sampler_states = {}
    for i, item in enumerate(spec["collectors"]):
        delivered = [read_json(p) for p in original_receipts.values()
                     if read_json(p)["collector_index"] == i]
        require(len(delivered) == item["completed_episodes"]
                and sum(r["env_steps"] for r in delivered) + item["env_steps"]
                == item["recorded_env_steps"], "Collector offset ledger mismatch")
        progress = read_json(parent / f"fleet/c{i}/progress.json")
        require(progress["env_steps"] == item["recorded_env_steps"],
                "Recorded collector offset changed")
        require(read_json(parent / f"fleet/c{i}/run.json")["resumed_delivered_episodes"] == 0
                and parent_config["budget"]["maximum_infrastructure_retries"] == 0,
                "Sampler history includes an unsupported prior collector restart")
        rng_entry = rng_manifest["collectors"][str(i)]
        rng_path = rng_manifest_path.parent / rng_entry["file"]
        require(sha256(rng_path) == rng_entry["sha256"]
                and rng_entry["source_records_sha256"]
                == sha256(pending[i][1] / "decisions.jsonl"), "Frozen sampler input mismatch")
        rng = torch.load(rng_path, map_location="cpu", weights_only=True)
        require(rng["schema_version"] == 1 and rng["env_steps"] == item["recorded_env_steps"]
                and rng["receipt_count"] == len(delivered) + 1
                and rng["parent_state_sha256"] == receipt["state_sha256"],
                "Frozen sampler cursor mismatch")
        sampler_states[i] = (rng_path, rng)
    frozen = {str(checkpoint / "state.pt"): receipt["state_sha256"]}
    for _, archive, entries, _ in pending:
        frozen[str(archive / "decisions.jsonl")] = sha256(archive / "decisions.jsonl")
        frozen.update({str(archive / entry["file"]): entry["sha256"] for entry in entries})
    new_base = (Path(config["output_root"]) / "ppo"
                / f"seed{config['learner_seeds'][0]}").resolve()
    require(not new_base.exists(), "Refusing to overwrite an existing continuation base")
    _, root, protocol_hash, source_hash = initialize_protocol(config_path)
    require(new_base == root / "ppo" / f"seed{config['learner_seeds'][0]}",
            "Continuation output root must be absolute")
    inbox = new_base / "fleet/inbox"
    inbox.mkdir(parents=True)
    for name, path in original_receipts.items():
        shutil.copyfile(path, inbox / name)
    recovered = [recover_receipt(new_base, i, item, *data)
                 for i, (item, data) in enumerate(zip(spec["collectors"], pending, strict=True))]
    rng_files = {}
    for index, (source_path, rng) in sampler_states.items():
        path = new_base / f"fleet/c{index}/sampling_rng.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        require(not path.exists(), "Refusing to replace a prepared collector RNG")
        shutil.copyfile(source_path, path)
        rng_files[str(index)] = dict(
            path=str(path.resolve()), sha256=sha256(path),
            archived_behavior_calls=rng["archived_behavior_calls"],
            unarchived_behavior_calls=rng["unarchived_behavior_calls"],
            source_cfm_calls=rng["source_cfm_calls"],
            checked_pending_cfm_decisions=len(pending[index][3]))
    preserved = {key: value for key, value in state.items()
                 if key not in ("protocol_sha256", "source_sha256", "progress",
                                "capture_cursor", "learner")}
    preserved["learner"] = {k: v for k, v in state["learner"].items() if k != "config"}
    before = state_digest(preserved)
    lifted = copy.deepcopy(state)
    lifted["protocol_sha256"], lifted["source_sha256"] = protocol_hash, source_hash
    lifted["learner"]["config"] = copy.deepcopy(config)
    lifted["capture_cursor"] = []
    lifted["progress"].update(
        source_sha256=source_hash, protocol_sha256=protocol_hash, pid=0, status="partial",
        heartbeat=0, last_activity=0, started_at=time.time(),
        parent_started_at=state["progress"]["started_at"],
        continuation_parent_state_sha256=receipt["state_sha256"])
    after = {key: value for key, value in lifted.items()
             if key not in ("protocol_sha256", "source_sha256", "progress",
                            "capture_cursor", "learner")}
    after["learner"] = {k: v for k, v in lifted["learner"].items() if k != "config"}
    require(state_digest(after) == before, "Checkpoint migration changed trained/RNG state")
    destination = new_base / "checkpoints" / checkpoint.name
    atomic_torch_save(lifted, destination / "state.pt")
    new_receipt = dict(receipt, state_sha256=sha256(destination / "state.pt"),
                       source_sha256=source_hash, protocol_sha256=protocol_hash,
                       parent_state_sha256=receipt["state_sha256"],
                       preserved_training_state_sha256=before)
    write_json(destination / "receipt.json", new_receipt)
    write_json(new_base / "latest_checkpoint.json",
               dict(path=str(destination.resolve()),
                    receipt_sha256=sha256(destination / "receipt.json")))
    for name, expected in frozen.items():
        require(sha256(name) == expected, f"Immutable parent input changed: {name}")
    result = dict(
        parent_checkpoint=str(checkpoint), parent_state_sha256=receipt["state_sha256"],
        checkpoint=str(destination), checkpoint_receipt=new_receipt,
        migrated_fields=["protocol_sha256", "source_sha256", "learner.config",
                         "progress.provenance", "capture_cursor"],
        checkpoint_resume_env_steps=state["progress"]["env_steps"],
        recovered_inflight_env_steps=sum(r["env_steps"] for _, r in recovered),
        recovered_receipts=[name for name, _ in recovered],
        collector_rng_files=rng_files,
        collector_rng_manifest_sha256=spec["collector_rng_manifest_sha256"],
        collector_recorded_offsets=[item["recorded_env_steps"] for item in spec["collectors"]],
        native_task_reward_sampler_optimizer_unchanged=True,
        immutable_parent_inputs=frozen,
        note="Same-run unconsumed behavior data, not fresh on-policy samples from a new run.",
    )
    write_json(root / "continuation_prepared.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(prepare(arguments.config), indent=2))
