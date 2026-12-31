"""Run one fleet phase with explicit continuation and native-driver success checks."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from roboloop.common import load_yaml, read_json, sha256, write_json


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def kernel_faults():
    result = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=15)
    require(result.returncode == 0, f"Cannot inspect GPU kernel events: {result.stderr}")
    return {line for line in result.stdout.splitlines()
            if re.search(r"Xid \(PCI:0000:(?:c3|e3):00\):", line, re.IGNORECASE)}


def matching_tensors(expected, actual):
    return expected.keys() == actual.keys() and all(
        torch.equal(expected[key].cpu(), actual[key].cpu()) for key in expected)


def verify_initial_policy(base, parent):
    snapshot = base / "policy_snapshots" / (
        f"env_{parent['progress']['env_steps']}_update_{parent['learner']['gradient_updates']}")
    if not (snapshot / "identity.json").exists():
        return None
    learner = parent["learner"]
    actor = torch.load(snapshot / "residual_actor.pt", map_location="cpu", weights_only=True)
    combo = torch.load(snapshot / "combo_policy.pt", map_location="cpu", weights_only=False)
    lora = load_file(str(snapshot / "native/lora.safetensors"))
    require(matching_tensors(learner["actor"], actor), "Restored actor differs from checkpoint")
    require(matching_tensors(learner["combo_state"]["gate"], combo["gate"]),
            "Restored gate differs from checkpoint")
    require(matching_tensors(learner["lora_state"], lora),
            "Restored LoRA differs from checkpoint")
    return str(snapshot)


def complete_captures(base, index):
    result = []
    for path in sorted((base / f"fleet/c{index}/trajectories/training").glob(
            "*/capture_manifest.json")):
        value = read_json(path)
        if value.get("completed"):
            require(value["env_steps"] > 0, "Empty supposedly complete validation episode")
            result.append(dict(path=str(path), env_steps=value["env_steps"]))
    return result


def renderer_evidence(base, index, expected_pci):
    path = base / f"fleet/c{index}/renderer.json"
    if not path.exists():
        return None
    evidence = read_json(path)
    require(evidence.get("renderer_cuda_initialized") is False,
            "Renderer subprocess initialized CUDA")
    require(evidence.get("render_pci_bus_id", "").lower() == expected_pci.lower(),
            "Actual renderer PCI identity differs from assigned GPU")
    require(evidence.get("renderer_process_pid") != read_json(
        base / f"fleet/c{index}/progress.json")["pid"],
        "Rendering is not process-isolated")
    require(evidence.get("nvidia_egl_context_refresh") and evidence.get("rgb_write_guard"),
            "Required H20 EGL guards missing")
    return evidence


def stop_owned_fleet(process, base):
    stop = base / "fleet/STOP"
    if not stop.exists():
        stop.write_text("guarded runner requested stop; preserve learner checkpoint\n")
    try:
        return process.wait(timeout=420)
    except subprocess.TimeoutExpired:
        # This process group was created solely for this phase, never a shared shell.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            return process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            return process.wait(timeout=30)


def run(config_path, mode, report_path, log_path):
    config = load_yaml(config_path)
    root = Path(config["output_root"])
    base = root / "ppo" / f"seed{config['learner_seeds'][0]}"
    prepared = read_json(root / "continuation_prepared.json")
    parent_path = Path(config["continuation"]["parent_checkpoint"]) / "state.pt"
    require(sha256(parent_path) == config["continuation"]["parent_state_sha256"],
            "Parent state changed before launch")
    parent = torch.load(parent_path, map_location="cpu", weights_only=False)
    faults_before = kernel_faults()
    write_json(root / f"{mode}_kernel_baseline.json", sorted(faults_before))
    argv = [sys.executable, str(Path(__file__).with_name("run_rl_baselines.py")),
            "--config", str(config_path), "--arm", "ppo", "--stage", "fleet"]
    baseline = int(parent["learner"]["gradient_updates"])
    report = dict(mode=mode, passed=False, started_at=time.time(),
                  parent_state_sha256=config["continuation"]["parent_state_sha256"],
                  preparation=prepared["checkpoint_receipt"]["preserved_training_state_sha256"])
    process = None
    initial = None
    requested_validation_stop = False
    try:
        with Path(log_path).open("xb") as log:
            process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            while True:
                faults = kernel_faults() - faults_before
                require(not faults, f"New NVIDIA Xid while this fleet owns GPUs: {sorted(faults)}")
                if initial is None:
                    initial = verify_initial_policy(base, parent)
                learner_path = base / "progress.json"
                learner = read_json(learner_path) if learner_path.exists() else {}
                evidence = [renderer_evidence(base, 0, "0000:C3:00.0"),
                            renderer_evidence(base, 1, "0000:E3:00.0")]
                if mode == "validate" and initial and all(evidence):
                    captures = [complete_captures(base, i) for i in range(2)]
                    if all(len(items) >= 2 and sum(x["env_steps"] for x in items) >= 3200
                           for items in captures) and learner.get("env_steps", 0) >= 148754 \
                            and learner.get("updates", 0) > baseline:
                        require(process.poll() is None, "Validation fleet exited before stop")
                        report.update(captures=captures, renderer_evidence=evidence,
                                      observed_learner=learner)
                        requested_validation_stop = True
                        code = stop_owned_fleet(process, base)
                        break
                code = process.poll()
                if code is not None:
                    require(mode == "train" and code == 0, f"Fleet exited early: {code}")
                    status = read_json(base / "fleet_status.json")
                    learner = read_json(base / "progress.json")
                    require(status["status"] == "completed" and not status["failures"]
                            and status["learner_exit_code"] == 0, "Fleet did not complete")
                    require(learner["env_steps"] == 200000 and learner["training_finished"]
                            and learner["updates"] > baseline, "Main budget/update evidence missing")
                    for i in range(2):
                        collector = read_json(base / f"fleet/c{i}/progress.json")
                        require(collector["status"] == "completed"
                                and collector["env_steps"] == 100000,
                                "Collector slice was not exhausted exactly")
                    final = read_json(base / "final_policy.json")
                    require(final["env_steps"] == 200000, "Final policy has wrong budget")
                    require(read_json(Path(final["path"]) / "identity.json")["sha256"]
                            == final["sha256"], "Final policy identity mismatch")
                    report.update(observed_learner=learner, renderer_evidence=evidence,
                                  final_policy=final)
                    break
                require(time.time() - report["started_at"] < (
                    7200 if mode == "validate" else 48 * 3600 + 360),
                    "Guarded phase wall limit exceeded")
                time.sleep(5)
        require(initial is not None, "Initial restored policy was never verified")
        require(not kernel_faults() - faults_before,
                "New NVIDIA Xid occurred during fleet shutdown")
        reference = read_json(base / "latest_checkpoint.json")
        destination = Path(reference["path"])
        receipt = read_json(destination / "receipt.json")
        require(sha256(destination / "receipt.json") == reference["receipt_sha256"]
                and sha256(destination / "state.pt") == receipt["state_sha256"],
                "Saved exit checkpoint failed integrity checks")
        saved = torch.load(destination / "state.pt", map_location="cpu", weights_only=False)
        changed = dict(
            actor=not matching_tensors(parent["learner"]["actor"], saved["learner"]["actor"]),
            gate=not matching_tensors(parent["learner"]["combo_state"]["gate"],
                                      saved["learner"]["combo_state"]["gate"]),
            lora=not matching_tensors(parent["learner"]["lora_state"],
                                      saved["learner"]["lora_state"]))
        require(any(changed.values()), "Optimizer counters advanced without changing policy")
        if mode == "validate":
            require(requested_validation_stop and receipt["env_steps"] >= 148754
                    and receipt["gradient_updates"] > baseline,
                    "Validation did not save actual continued learning")
        report.update(passed=True, initial_policy_bitwise_verified=initial,
                      final_checkpoint=str(destination), checkpoint_receipt=receipt,
                      process_exit_code=code, intentional_validation_stop=requested_validation_stop,
                      continued_policy_changed=changed,
                      validation_updates_discarded=mode == "validate", finished_at=time.time())
        return report
    except BaseException as error:
        report.update(error=repr(error), finished_at=time.time())
        if process is not None and process.poll() is None:
            report["stop_exit_code"] = stop_owned_fleet(process, base)
        raise
    finally:
        write_json(report_path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("validate", "train"), required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--log", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(Path(args.config), args.mode, args.report, args.log), indent=2))
