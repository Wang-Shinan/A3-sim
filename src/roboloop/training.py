from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

from .common import ROOT, load_yaml, process_lock, read_json, sha256, storage, use_vendor, write_json


def latest_checkpoint(output):
    candidates = [p for p in Path(output).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(candidates, key=lambda p: int(p.name.split("-")[-1])) if candidates else None


def require_full_resume(checkpoint):
    checkpoint = Path(checkpoint)
    for name in ("model.safetensors", "training_state.json", "scheduler.bin"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"Resume requires {name}; use --init-checkpoint for a new warm-start run")
    if not list(checkpoint.glob("optimizer*.bin")) or not list(checkpoint.glob("random_states*.pkl")):
        raise ValueError("A deployment snapshot is not a full resume point (optimizer/RNG missing)")
    return read_json(checkpoint / "training_state.json")["step"]


def run(config, output=None, steps=None, resume=False, init_checkpoint=None, gate_updates=None,
        dataset=None):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use doctor/data/sim-check on CPU; training requires a GPU.")
    use_vendor()
    cfg = load_yaml(config)
    options = cfg["training"].copy()
    if steps is not None:
        options["steps"] = int(steps)
    if options["steps"] <= 0 or options["save_steps"] <= 0 or 2000 % options["save_steps"]:
        raise ValueError("Positive steps required; save_steps must divide 2000 for permanent exports")
    names = [n.strip() for n in (dataset or "a3").split(",") if n.strip()]
    output = Path(output or storage() / "runs/reki_a3_2000").resolve()
    output.mkdir(parents=True, exist_ok=True)
    with process_lock(output / "train.lock"):
        checkpoint = latest_checkpoint(output)
        if resume and checkpoint is None:
            raise ValueError("--resume requires an existing full checkpoint")
        if not resume and (checkpoint is not None or (output / "run.json").exists()):
            raise ValueError("Run exists. Use --resume or choose a new output directory")
        start_step = require_full_resume(checkpoint) if resume else 0
        if options["steps"] <= start_step:
            raise ValueError("Target steps must exceed the resumed optimizer step")
        from .artifacts import preserve_checkpoint, verify_files
        from .data import dataset_registry, prepare_group, register_a3

        registry = dataset_registry()
        if unknown := [n for n in names if n not in registry]:
            raise ValueError(f"Unknown datasets {unknown}; registered: {sorted(registry)}")
        manifests = read_json(ROOT / "manifests/artifacts.json")
        for name in names:
            raw = storage() / registry[name]["raw"]
            if entry_manifest := registry[name].get("manifest"):
                verify_files(raw, manifests[entry_manifest]["files"])
            elif not (raw / "meta/info.json").is_file():
                raise ValueError(f"{name}: missing dataset at {raw}")
        audits = prepare_group(names)
        processor = storage() / manifests["processor"]["directory"]
        verify_files(processor, manifests["processor"]["files"])
        initial = Path(init_checkpoint or storage() / manifests["base"]["directory"]).resolve()
        if init_checkpoint is None:
            verify_files(initial, manifests["base"]["files"])
        if not (initial / "model.safetensors").exists():
            raise ValueError(f"Missing initial weights: {initial}")
        identity = dict(
            datasets={
                name: dict(
                    split=audits["datasets"][name]["train_episodes"],
                    validation=audits["datasets"][name]["validation_episodes"],
                    dataset_revision=audits["datasets"][name]["dataset_revision"],
                )
                for name in names
            },
            normalization=audits["normalization"],
            training={
                k: v
                for k, v in options.items()
                if k not in ("steps", "save_steps", "logging_steps", "num_workers")
            },
        )
        if resume and (output / "run.json").exists():
            old = read_json(output / "run.json")
            if old["identity"] != identity:
                raise ValueError("Resume config/data changed; start a new run with --init-checkpoint")
        run_record = dict(
            identity=identity,
            initial_checkpoint=str(initial),
            initial_weight_sha256=sha256(initial / "model.safetensors"),
            resume_from_step=start_step,
            target_steps=options["steps"],
            created_at=time.time(),
            sources=read_json(ROOT / "manifests/sources.json"),
            checkpoint_state_resume="native optimizer/scheduler/RNG; not bitwise dataloader replay",
        )
        write_json(output / "run.json", run_record)
        os.environ["REKI_DATASETS_ROOT"] = str(storage() / "training_data")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        register_a3()
        import numpy as np
        from reki.data.robotics import factory

        original_loader = factory.load_lerobot_dir

        def loader(name, path, **kwargs):
            leaf = audits["datasets"][name]
            ds = original_loader(name, path, episodes=leaf["train_episodes"], **kwargs)
            if len(ds) != leaf["train_frames"] or set(ds.hf_dataset.unique("episode_index")) != set(
                leaf["train_episodes"]
            ):
                raise ValueError("Validation episodes leaked into the training loader")
            stats = read_json(Path(path) / "meta/stats.json")
            ds.meta.stats = {k: {s: np.asarray(v) for s, v in block.items()} for k, block in stats.items()}
            return ds

        factory.load_lerobot_dir = loader
        spec = importlib.util.spec_from_file_location(
            "roboloop_native_train", ROOT / "vendor/reki/scripts/train.py"
        )
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        from reki.policy.checkpoint import load_pretrained_weights
        from reki.policy.configuration import RekiConfig
        from reki.policy.modeling import RekiModel

        def build_policy(train_cfg, ds, device="cuda", dtype="bfloat16"):
            model = RekiModel(
                RekiConfig.from_train_config(train_cfg, device=device, dtype=dtype), load_vlm_weights=False
            )
            load_pretrained_weights(model, str(initial))
            if train_cfg.gradient_checkpointing:
                model.model.vlm_with_expert.gradient_checkpointing = True
            write_json(
                output / "parameter_counts.json",
                dict(
                    total=sum(p.numel() for p in model.parameters()),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                ),
            )
            return model

        native.build_policy = build_policy
        original_save = native._save_checkpoint

        def save(accelerator, policy, step, epoch, train_cfg, emas=None):
            original_save(accelerator, policy, step, epoch, train_cfg, emas)
            from reki.inference.spec import build_inference_spec, save_inference_spec

            cp = output / f"checkpoint-{step}"
            inference, stats = build_inference_spec(
                train_cfg, dataset="a3" if "a3" in names else names[0]
            )
            if (inference.state_dim, inference.action_dim, inference.n_action_steps) != (8, 8, 20):
                raise ValueError("Bad inference export contract")
            save_inference_spec(cp, inference, stats)
            write_json(
                cp / "a3_provenance.json",
                dict(
                    **run_record,
                    optimizer_step=step,
                    action_mode="absolute joint position",
                    right_arm="reset hold targets",
                    ema=False,
                ),
            )
            write_json(
                cp / "verified.json", dict(model="REKI", step=step, sha256=sha256(cp / "model.safetensors"))
            )
            preserve_checkpoint(cp, output / "permanent_weights", step)

        native._save_checkpoint = save
        original_micro = native._micro_step

        def micro(*args, **kwargs):
            result = original_micro(*args, **kwargs)
            if not torch.isfinite(result[0]).all() or (
                result[2] is not None and not torch.isfinite(torch.as_tensor(result[2])).all()
            ):
                raise FloatingPointError("Nonfinite loss or gradient; training stopped")
            return result

        native._micro_step = micro
        actual_step = start_step
        gate_passed = False
        original_step = native.StochasticRoundingAdamW.step

        @torch.no_grad()
        def optimizer_step(self, *args, **kwargs):
            nonlocal actual_step, gate_passed
            probes = []
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if not torch.isfinite(p.grad).all():
                        raise FloatingPointError("Nonfinite optimizer gradient")
                    if len(probes) < 4:
                        idx = int(p.grad.detach().abs().reshape(-1).argmax())
                        probes.append((p, idx, p.detach().reshape(-1)[idx].float().clone()))
            if not probes:
                raise RuntimeError("Optimizer received no gradients")
            result = original_step(self, *args, **kwargs)
            actual_step += 1
            delta = max(float((p.detach().reshape(-1)[i].float() - before).abs()) for p, i, before in probes)
            if not np.isfinite(delta):
                raise FloatingPointError("Nonfinite updated parameters")
            record = dict(
                step=actual_step,
                optimizer_called=True,
                finite=True,
                parameter_sample_max_delta=delta,
                time=time.time(),
                cuda_peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            )
            with (output / "optimizer_metrics.jsonl").open("a") as stream:
                stream.write(__import__("json").dumps(record) + "\n")
            if delta > 0 and not gate_passed:
                write_json(output / "optimizer_gate.json", record)
                gate_passed = True
            if actual_step >= start_step + 5 and not gate_passed:
                raise RuntimeError("No real parameter change after five optimizer updates")
            return result

        native.StochasticRoundingAdamW.step = optimizer_step
        original_finish = native._finish_optimizer_step

        def finish(accelerator, policy, scheduler, emas, step):
            original_finish(accelerator, policy, scheduler, emas, step)
            if gate_updates and actual_step - start_step >= gate_updates:
                save(accelerator, policy, actual_step, 0, active_cfg[0], emas)
                write_json(output / "gate_completed.json", dict(step=actual_step, pilot_only=True))
                raise SystemExit(0)

        # The default path is the unchanged native loop. A short gate uses its same micro/optimizer path.
        active_cfg = [None]
        if gate_updates:
            old_build = native.build_policy

            def capture_cfg(train_cfg, *args, **kwargs):
                active_cfg[0] = train_cfg
                return old_build(train_cfg, *args, **kwargs)

            native.build_policy = capture_cfg
            native._finish_optimizer_step = finish
        native.train(
            resume=resume,
            output_dir=str(output),
            dataset=names if len(names) > 1 else names[0],
            vlm_model_id=str(processor),
            pretrained_path=str(initial),
            state_mlp_embodiments={"a3_left_joint": 8},
            **options,
        )
        write_json(output / "training_done.json", dict(optimizer_step=actual_step, finished_at=time.time()))
