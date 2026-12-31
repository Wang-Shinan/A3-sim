"""Score the Advanced snapshot checkpoints with the historical Public100 rollout protocol."""

import argparse
import os
from pathlib import Path

from roboloop.common import read_json, sha256, use_vendor, write_json
from roboloop.evaluation import Progress, summarize
from roboloop.policy import RekiA3Policy


class ChunkPolicy(RekiA3Policy):
    def bind_env(self, env):
        super().bind_env(env)
        self.env = env

    def act(self, observation, task):
        action = super().act(observation, task)
        self.env.render_cameras = not self.queue
        return action


class SlotProgress(Progress):
    def add_frame(self, observation, action, info, **kwargs):
        self.final_slots = sum(int(cookie) >= 0 for cookie in info["target_slot_occupancy"])
        super().add_frame(observation, action, info, **kwargs)


class VegaPredictor:
    def __init__(self, run):
        import numpy as np
        import torch
        from train_vega_a3 import ALIGNMENT_WEIGHT, VegaA3, assets, openvla_components

        base, _ = assets(run, verify=False)
        vla, action, proprio, dino, self.processor, self.tokenizer = openvla_components(base)
        self.device = torch.device("cuda:0")
        model = VegaA3(vla, action, proprio, dino, None, ALIGNMENT_WEIGHT).to(self.device).eval()
        self.parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
        for parameter in self.parameters.values():
            parameter.data = parameter.data.float()
        self.model = model.requires_grad_(False)
        normalization = read_json(run / "provenance/dataset_index.json")["normalization_q01_q99"]
        self.state_bounds = normalization["state"]
        self.low, self.high = np.asarray(normalization["action"], dtype=np.float32)

    def load(self, checkpoint):
        import torch
        from safetensors.torch import load_file

        values = load_file(checkpoint / "trainable.safetensors")
        if values.keys() != self.parameters.keys():
            raise ValueError("VEGA checkpoint does not match trainable model parameters")
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                parameter.copy_(values[name])

    def reset(self):
        pass

    def predict(self, images, state, task):
        import numpy as np
        import torch
        from PIL import Image
        from train_vega_a3 import BF16, prepare_batch
        from vega_a3_data import normalize

        example = dict(
            images=[Image.fromarray(images[name]) for name in ("camera_top", "camera_wrist_left", "camera_wrist_right")],
            state=normalize(state, self.state_bounds), task=task, actions=np.zeros((20, 8), dtype=np.float32),
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=BF16):
            pixels, ids, attention, proprio, _ = prepare_batch(
                [example], self.processor, self.tokenizer, lambda image: image, self.device,
            )
            normalized = self.model.predict(pixels, ids, attention, proprio)[0].float().cpu().numpy()
        return self.low + (np.clip(normalized, -1, 1) + 1) * 0.5 * (self.high - self.low)


def checkpoint_protocol(run, kind, step, baseline):
    checkpoint = run / "train" / f"checkpoint-{step:05d}"
    state = checkpoint / "training_state.json"
    receipt = read_json(state)
    if kind == "vega":
        audit = read_json(run / "train/checkpoint_verification.json")[str(step)]
        recipe = read_json(run / "train/training_recipe.json")
        if (receipt["step"], audit["receipt_sha256"], receipt["recipe_sha256"]) != (
            step, sha256(state), sha256(run / "train/training_recipe.json"),
        ) or sha256(Path(recipe["dataset_index"])) != recipe["dataset_index_sha256"]:
            raise ValueError(f"VEGA checkpoint lineage mismatch at {checkpoint}")
        weights = {"trainable.safetensors": receipt["files"]["trainable.safetensors"]}
        job = receipt["job_id"]
        inference = "VEGA OFT with snapshot q01/q99 normalization and no image augmentation"
    else:
        audit = read_json(run / "verification.json")
        if receipt["cumulative_step"] != step or Path(audit["checkpoint"]) != checkpoint:
            raise ValueError(f"REKI checkpoint lineage mismatch at {checkpoint}")
        weights = {name: receipt["files"][name]["sha256"] for name in ("expert.safetensors", "projector.safetensors")}
        job = receipt["training_job_id"]
        inference = "DINOv3-REKI with the historical proprio and action normalization"
    historical = baseline / "evaluation/step50000/protocol.json"
    prior = read_json(historical)
    keys = ("seeds", "task", "profile", "source_column", "control_hz", "max_steps",
            "prompt_style", "hold_steps", "success_conditions")
    return dict(
        **{key: prior[key] for key in keys}, model=kind, step=step, checkpoint=str(checkpoint),
        training_job_id=job, checkpoint_state_sha256=sha256(state), weight_sha256=weights,
        historical_protocol=str(historical), historical_protocol_sha256=sha256(historical),
        policy=inference, chunk_actions=20, force_inputs=False,
        evaluator_sha256=sha256(Path(__file__)),
    )


def evaluate(run, kind, step, baseline, load_policy):
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

    protocol = checkpoint_protocol(run, kind, step, baseline)
    dest = run / "evaluation" / f"step{step:05d}"
    protocol_path = dest / "protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError(f"Existing evaluation has incompatible protocol: {dest}")
    else:
        write_json(protocol_path, protocol)

    protocol_sha = sha256(protocol_path)
    job = os.environ["ROBOLOOP_EVAL_JOB"]
    job_path = dest / "jobs" / f"{job}.json"
    worker = dict(job_id=job, pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                  protocol_sha256=protocol_sha, log=os.environ["ROBOLOOP_EVAL_LOG"])
    rows, receipts = [], []
    policy = None
    for seed in protocol["seeds"]:
        episode = dest / "episodes" / str(seed)
        path = episode / "result.json"
        if path.exists():
            row = read_json(path)
            if (row["seed"], row["protocol_sha256"], row["completed"]) != (seed, protocol_sha, True):
                raise ValueError(f"Existing seed does not match evaluation protocol: {path}")
        else:
            if policy is None:
                write_json(job_path, dict(worker, status="running"))
                checkpoint = Path(protocol["checkpoint"])
                for name, digest in protocol["weight_sha256"].items():
                    if sha256(checkpoint / name) != digest:
                        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint / name}")
                policy = load_policy(checkpoint)
            attempt = episode / "attempts" / job
            write_json(attempt / "started.json", dict(seed=seed, job_id=job, protocol_sha256=protocol_sha))
            criteria = protocol["success_conditions"]
            benchmark = make_cookie_benchmark(
                task=protocol["task"], profile=protocol["profile"], source_column=protocol["source_column"],
                prompt_style=protocol["prompt_style"], max_steps=protocol["max_steps"],
                strict_policy_completion=True, success_hold_steps=protocol["hold_steps"],
                slot_tolerance_m=tuple(criteria["slot_tolerance_m"]),
                wall_contact_tolerance_m=criteria["wall_contact_tolerance_m"],
            )
            if benchmark.config.control_hz != protocol["control_hz"]:
                raise ValueError("Simulator control rate changed")
            env = benchmark.create_env(render_cameras=True)
            observer = SlotProgress(attempt, seed)
            try:
                score = benchmark.run_episode(policy, seed, env=env, diagnostic=observer)
            finally:
                observer.close()
                env.close()
            row = dict(seed=seed, completed=True, strict_success=bool(score.success),
                       final_placed=int(score.cookies_in_target), final_slots=observer.final_slots,
                       score=score.to_dict(), protocol_sha256=protocol_sha, eval_job_id=job,
                       training_job_id=protocol["training_job_id"], checkpoint=protocol["checkpoint"])
            write_json(path, row)
            print(f"{kind} step={step} seed={seed} strict={score.success} placed={row['final_placed']} "
                  f"slots={row['final_slots']} steps={score.steps}", flush=True)
        rows.append(row)
        receipts.append(dict(seed=seed, eval_job_id=row["eval_job_id"], result_path=str(path),
                             result_sha256=sha256(path)))

    summary_path = dest / "summary.json"
    summary = dict(**summarize(rows), sum_final_slots=sum(row["final_slots"] for row in rows),
                   seeds=receipts, protocol_sha256=protocol_sha, checkpoint=protocol["checkpoint"],
                   training_job_id=protocol["training_job_id"])
    if summary_path.exists() and read_json(summary_path) != summary:
        raise ValueError(f"Existing summary disagrees with seed outputs: {summary_path}")
    if not summary_path.exists():
        write_json(summary_path, summary)
    if policy is not None:
        write_json(job_path, dict(worker, status="completed", summary=str(summary_path)))
    print(f"{kind} step={step} strict={summary['strict_successes']}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("reki", "vega"))
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("steps", type=int, nargs="+")
    args = parser.parse_args()
    use_vendor()

    predictor = None

    def load_policy(checkpoint):
        nonlocal predictor
        if args.model == "vega":
            if predictor is None:
                predictor = VegaPredictor(args.run)
            predictor.load(checkpoint)
        else:
            from run_dino_reki_public100_50k import load_components, load_initial

            if predictor is None:
                predictor, vision, expert = load_initial()
                load_components(checkpoint, vision, expert)
                predictor.policy.eval().requires_grad_(False)
        return ChunkPolicy(predictor=predictor)

    for step in args.steps:
        evaluate(args.run, args.model, step, args.baseline, load_policy)


if __name__ == "__main__":
    main()
