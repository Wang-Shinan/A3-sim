"""Offline A3 RGB geometry probe. No action rollout, action training or scoring change."""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from hashlib import sha256 as bytes_sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboloop.common import read_json, sha256, storage  # noqa: E402

ARCHIVE = "rl/ppo_s20261107_six_modes_20261101"
BASE_CHECKPOINT = Path(
    "/workspace/a3_dual_arm_sim/parallel_20k_20261028/runs/reki-public100-s2024/model/checkpoint-20000"
)
BASE_SHA256 = "dcd252adec492f5673cb6109241011cbecf40d8485d2445f66fd96b681256640"
WEIGHTS = "models/dinov3_vits16_timm_3bf4720/model.safetensors"
MODEL_ID = "timm/vit_small_patch16_dinov3.lvd1689m@3bf4720a82ec2066db88137180ff1f83a675cef0"
RGB_KEYS = ("front", "left_wrist", "right_wrist")
POSE_FIXTURES = ((41002, 440), (41003, 440), (41003, 455))
N_OBJECTS = 16
SEED = 20261119
SPLITS = {"train": (615100, 64), "dev": (615250, 12), "test": (615300, 24)}
COUNT_RANGE = tuple(range(11))
UPDATES, BATCH_SIZE = 900, 24
SLOT_Y = np.arange(-2, 3) * (19.0 / 3)
PASS = {"count_exact": 0.90, "instance_recall_at_3mm": 0.90, "paired_layout_success": 0.90}


def write_new(path, value):
    text = json.dumps(value, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def plan():
    return dict(
        scope="RGB-only counterfactuals, static A3 simulator renders; not policy rollouts or real-world evidence.",
        splits={name: list(range(start, start + count)) for name, (start, count) in SPLITS.items()},
        layout_per_seed="0..10 pieces and a paired 10-piece layout with a +/-6 mm shift of the +X row.",
        source_control="The same ten source cookies are hidden or placed in the box across all layouts.",
        view_control="All layouts of a seed share the same arm pose, camera, lighting and box pose.",
        pose_fixtures=[list(x) for x in POSE_FIXTURES],
        labels="Box-local XY of placed pieces; does not count only upright or evaluator-assigned pieces.",
        rgb_keys=list(RGB_KEYS), train_seed=SEED, updates=UPDATES, batch_size=BATCH_SIZE,
        optimizer={"name": "AdamW", "lr": 0.0005, "weight_decay": 0.0001},
        model_id=MODEL_ID, base_weight_sha256=BASE_SHA256, pass_metrics=PASS,
        pair_rule="Both counts 10, each +X row has five predicted centers, baseline row drift <=5 mm, "
                  "shifted row drift >5 mm, signed drift difference within 3 mm of true displacement.",
        recipe_sha256=sha256(Path(__file__)),
    )


def historical_frame(seed, frame):
    run = storage() / ARCHIVE / "runs/2x5-basic/trajectories" / str(seed)
    receipt = read_json(run / "capture_manifest.json")
    transitions = (run / "transitions.jsonl").read_bytes()
    assert receipt["completed"] and bytes_sha256(transitions).hexdigest() == receipt["transitions_sha256"]
    row = json.loads(transitions.splitlines()[frame])
    assert row["observation_frame"] == frame
    entry = next(x for x in receipt["archives"] if x["start"] <= frame < x["start"] + x["count"])
    raw = (run / entry["file"]).read_bytes()
    assert bytes_sha256(raw).hexdigest() == entry["sha256"]
    assert tuple(receipt["cameras"]) == RGB_KEYS
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        offset = frame - entry["start"]
        assert data["frame_index"][offset] == frame
        rgb = data["rgb"][offset]
    return rgb, np.asarray(row["observation_state"][:8], dtype=np.float32)


def render(out):
    sys.path.insert(0, str(storage() / ARCHIVE / "source/vendor/a3/src"))
    import mujoco
    from a3_dual_arm_sim.contracts import LEFT_JOINTS
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    from OpenGL import GL

    fixtures = [historical_frame(*x)[1] for x in POSE_FIXTURES]
    benchmark = make_cookie_benchmark(
        task="2x5", profile="medium", source_column="1", prompt_style="training",
        strict_policy_completion=True, success_hold_steps=20, max_steps=1600,
    )
    options = dict(
        randomize_cookies=True, randomize_boxes=True,
        source_bin_noise_m=benchmark.source_bin_noise_m,
        target_bin_noise_m=benchmark.target_bin_noise_m,
        target_bin_yaw_noise_rad=benchmark.target_bin_yaw_noise_rad,
        randomization_profile=benchmark.profile,
        randomization_settings=benchmark.randomization_settings,
    )
    env = benchmark.create_env(render_cameras=False)
    render_rows = []
    rows = sum(n for _, n in SPLITS.values()) * (len(COUNT_RANGE) + 1)
    path = out / "rgb.npy"
    if path.exists() or (out / "labels.json").exists():
        raise FileExistsError(path)
    rgb = np.lib.format.open_memmap(path, mode="w+", shape=(rows, 3, 256, 256, 3), dtype=np.uint8)
    ids = tuple(range(60, 70))
    addresses = [int(env.model.jnt_qposadr[env._cookie_joints[i]]) for i in ids]
    bodies = [env._cookie_bodies[i] for i in ids]
    idx = 0
    try:
        for split, seeds in plan()["splits"].items():
            for seed in seeds:
                env.render_cameras = False
                env.reset(seed=seed, options=options)
                env.render_cameras = True
                rng = np.random.default_rng(np.random.SeedSequence([seed, SEED]))
                pose_idx = seed % len(fixtures)
                state = fixtures[pose_idx]
                for name, value in zip(LEFT_JOINTS, state[:7], strict=True):
                    env.data.qpos[env._qpos_ids[name]] = value
                for joint in env._finger_joints["L"]:
                    env.data.qpos[env.model.jnt_qposadr[joint]] = (1 - state[-1]) * env.GRIPPER_RANGE_M
                env.data.qvel[:] = 0
                mujoco.mj_forward(env.model, env.data)
                origin = env.data.xpos[env._target_bin_body].copy()
                rotation = env.data.xmat[env._target_bin_body].reshape(3, 3).copy()
                quat = env.data.xquat[env._target_bin_body].copy()
                coordinates = np.stack([
                    np.repeat(np.array([-28.0, 28.0]) + rng.uniform(-1.2, 1.2, 2), 5),
                    np.tile(np.arange(-2, 3) * 6.6, 2) + np.repeat(rng.uniform(-0.8, 0.8, 2), 5)
                    + rng.uniform(-0.075, 0.075, 10),
                ], axis=-1)
                permutation = rng.permutation(10)
                shift = 6.0 if seed % 2 == 0 else -6.0
                for name, count in [("partial" if n < 10 else "aligned", n) for n in COUNT_RANGE] + [("shifted", 10)]:
                    order = permutation[:count]
                    centers = coordinates.copy()
                    if name == "shifted":
                        centers[5:, 1] += shift
                    if name == "partial":
                        centers[:5, 1] += rng.uniform(-6.0, 6.0)
                        centers[5:, 1] += rng.uniform(-6.0, 6.0)
                    for i, adr in enumerate(addresses):
                        env.data.qpos[adr : adr + 3] = [2.0, -1.0, 0.4 + i * 0.07]
                        env.data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
                    for i in order:
                        adr = addresses[i]
                        local = np.r_[centers[i] / 1000, env._target_cookie_center_z]
                        env.data.qpos[adr : adr + 3] = origin + rotation @ local
                        env.data.qpos[adr + 3 : adr + 7] = quat
                    mujoco.mj_forward(env.model, env.data)
                    xy_mm = ((env.data.xpos[np.asarray(bodies)[order]] - origin) @ rotation)[:, :2] * 1000
                    np.testing.assert_allclose(xy_mm, centers[order], atol=1e-7)
                    obs = env._observation()
                    rgb[idx] = np.stack([obs[f"observation.images.{key}"] for key in RGB_KEYS])
                    assert rgb[idx, 0].std() > 8 and rgb[idx, 1].std() > 8
                    render_rows.append(dict(
                        split=split, seed=seed, pose_fixture=list(POSE_FIXTURES[pose_idx]), row=idx,
                        case=name, count=count, xy_mm=xy_mm.tolist(), shift_mm=shift if name == "shifted" else 0,
                    ))
                    idx += 1
            print(f"Rendered {split}: {len(seeds)} scene groups", flush=True)
        assert idx == len(render_rows) == len(rgb)
        env._renderer._gl_context.make_current()
        renderer = {
            key: GL.glGetString(enum).decode() for key, enum in
            (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION))
        }
    finally:
        env.close()
    rgb.flush()
    write_new(out / "labels.json", dict(rows=render_rows, rgb_sha256=sha256(path), renderer=renderer))


def encode(out, device):
    import torch

    from roboloop.dino_reki import DINO_DIM, GRID, DinoEncoder

    path = out / "rgb.npy"
    receipt = read_json(out / "labels.json")
    assert sha256(path) == receipt["rgb_sha256"]
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    features_path = out / "patches.npy"
    if features_path.exists() or (out / "patches.json").exists():
        raise FileExistsError(features_path)
    features = np.lib.format.open_memmap(
        features_path, mode="w+", shape=(len(rgb), 3, GRID, GRID, DINO_DIM), dtype=np.float16
    )
    encoder = DinoEncoder.from_weights(storage() / WEIGHTS).to(device)
    for start in range(0, len(rgb), 16):
        batch = torch.from_numpy(np.array(rgb[start : start + 16])).to(device)
        patch = encoder(batch)
        assert torch.isfinite(patch).all() and patch.std().item() > 0
        features[start : start + len(batch)] = patch.half().cpu().numpy()
    features.flush()
    write_new(out / "patches.json", dict(
        shape=list(features.shape), dtype="float16", rgb_sha256=receipt["rgb_sha256"],
        weights_sha256=sha256(storage() / WEIGHTS), feat_sha256=sha256(features_path),
        recipe_sha256=plan()["recipe_sha256"], torch_version=str(torch.__version__),
    ))
    print(f"Encoded {len(rgb)} scenes with real DINOv3 patch tokens", flush=True)


def feature_data(out):
    features_path = out / "patches.npy"
    feature_meta = read_json(out / "patches.json")
    label_meta = read_json(out / "labels.json")
    assert feature_meta["rgb_sha256"] == label_meta["rgb_sha256"]
    assert feature_meta["feat_sha256"] == sha256(features_path)
    features = np.load(features_path, mmap_mode="r", allow_pickle=False)
    labels = label_meta["rows"]
    assert list(features.shape) == feature_meta["shape"] and len(features) == len(labels)
    assert all(i == row["row"] for i, row in enumerate(labels))
    return features, labels


def fit(out, device):
    import torch
    from scipy.optimize import linear_sum_assignment
    from torch.nn import functional as F

    from roboloop.dino_reki import SpatialHead

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(SEED)
    features, labels = feature_data(out)
    indices = np.array([row["row"] for row in labels if row["split"] == "train"])
    assert len(indices) == SPLITS["train"][1] * (len(COUNT_RANGE) + 1)
    assert {labels[i]["seed"] for i in indices} == set(plan()["splits"]["train"])
    feats = torch.from_numpy(np.array(features[indices])).to(device)
    target_counts = np.array([labels[i]["count"] for i in indices], dtype=np.int64)
    target_xy = np.zeros((len(indices), N_OBJECTS, 2), dtype=np.float32)
    for i, idx in enumerate(indices):
        xy = labels[idx]["xy_mm"]
        target_xy[i, :len(xy)] = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    coords = torch.from_numpy(target_xy).to(device)
    count = torch.from_numpy(target_counts).to(device)
    weight_path = out / "spatial_head.safetensors"
    if weight_path.exists():
        raise FileExistsError(weight_path)
    model = SpatialHead(max_objects=N_OBJECTS).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0001)
    scale = torch.tensor([30.0, 15.0], device=device)
    count_bins = torch.arange(N_OBJECTS + 1, device=device)
    observed_losses = []
    for step in range(UPDATES):
        draw = rng.choice(len(indices), BATCH_SIZE, replace=False)
        k = torch.as_tensor(draw, device=device)
        xyz = coords[k]
        y = model(feats[k])
        with torch.no_grad():
            cost = ((y.xy_mm[:, :, None] - xyz[:, None, :]) / scale).abs().sum(dim=-1)
            cost -= 0.25 * y.presence_logits.sigmoid()[:, :, None]
            cpu_cost = cost.cpu().numpy()
            matches = [linear_sum_assignment(c[:, :int(n)]) for c, n in zip(
                cpu_cost, target_counts[draw], strict=True
            )]
            index = np.concatenate([np.full(len(i), b) for b, (i, _) in enumerate(matches)])
            p = np.concatenate([i for i, _ in matches])
            q = np.concatenate([j for _, j in matches])
            index, p, q = (torch.from_numpy(x.astype(np.int64)).to(device) for x in (index, p, q))
            present = torch.zeros_like(y.presence_logits)
            present[index, p] = 1
        distance = ((y.xy_mm[index, p] - xyz[index, q]) / scale).abs().sum() / max(1, len(index))
        expected_count = y.count_logits.softmax(dim=-1) @ count_bins.float()
        loss = (
            F.cross_entropy(y.count_logits, count[k]) + 0.2 * F.smooth_l1_loss(expected_count, count[k].float())
            + F.binary_cross_entropy_with_logits(y.presence_logits, present) + 4.0 * distance
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0:
            value = float(loss.detach())
            assert np.isfinite(value)
            observed_losses.append({"update": step + 1, "loss": value})
            print(f"Spatial head update {step + 1}/{UPDATES}: loss={value:.4f}", flush=True)
    with weight_path.open("xb") as stream:
        from safetensors.torch import save

        stream.write(save({key: value.detach().cpu() for key, value in model.state_dict().items()}))
    write_new(out / "fit.json", dict(
        model_sha256=sha256(weight_path), features_sha256=sha256(out / "patches.npy"),
        losses=observed_losses, examples=len(indices), train_seeds=plan()["splits"]["train"],
        updates=UPDATES, dino_updates=0, action_updates=0,
    ))


def trained_head(out, device):
    from safetensors.torch import load_file

    from roboloop.dino_reki import SpatialHead

    path = out / "spatial_head.safetensors"
    assert sha256(path) == read_json(out / "fit.json")["model_sha256"]
    model = SpatialHead(max_objects=N_OBJECTS)
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval()


def decode(output):
    import torch

    counts = output.count_logits.argmax(dim=-1)
    ranking = output.presence_logits.argsort(dim=-1, descending=True)
    coords = output.xy_mm.gather(1, ranking[..., None].expand(-1, -1, 2))
    conf = output.count_logits.softmax(dim=-1).gather(1, counts[:, None])
    if not torch.isfinite(coords).all() or not torch.isfinite(conf).all():
        raise ValueError("Nonfinite spatial prediction")
    return [
        (int(n), xy[:int(n)].tolist(), float(p))
        for n, xy, p in zip(counts.cpu(), coords.cpu(), conf.cpu().reshape(-1), strict=True)
    ]


def evaluate(out, device):
    import torch
    from scipy.optimize import linear_sum_assignment

    features, labels = feature_data(out)
    model = trained_head(out, device)
    result = {"scope": plan()["scope"], "pass_metrics": PASS, "splits": {}}
    for split in ("dev", "test"):
        rows = [r for r in labels if r["split"] == split]
        assert {r["seed"] for r in rows} == set(plan()["splits"][split])
        estimates, errors, by_seed = [], [], defaultdict(dict)
        with torch.no_grad():
            for offset in range(0, len(rows), 24):
                sel = [r["row"] for r in rows[offset : offset + 24]]
                x = torch.from_numpy(np.array(features[sel])).to(device)
                estimates += decode(model(x))
        n_close, n_labels, n_predicted = 0, 0, 0
        per_count = defaultdict(lambda: [0, 0])
        scored = []
        for row, (n, xy, conf) in zip(rows, estimates, strict=True):
            n_predicted += n
            n_labels += row["count"]
            ref = np.array(row["xy_mm"]).reshape(-1, 2)
            pred = np.array(xy).reshape(-1, 2)
            distances = np.linalg.norm(ref[:, None] - pred[None], axis=-1)
            i, j = linear_sum_assignment(distances)
            matched = distances[i, j]
            errors.extend(matched.tolist())
            n_close += int(np.count_nonzero(matched <= 3.0))
            per_count[row["count"]][0] += n == row["count"]
            per_count[row["count"]][1] += 1
            r = dict(row, predicted_count=n, predicted_xy_mm=xy, uncalibrated_count_confidence=conf,
                     matched_error_mm=matched.tolist())
            scored.append(r)
            if row["case"] in {"aligned", "shifted"}:
                by_seed[r["seed"]][r["case"]] = r
        pairs = []
        for seed, pair in by_seed.items():
            a, b = pair["aligned"], pair["shifted"]
            drifts = []
            for r in (a, b):
                xp = np.asarray(r["predicted_xy_mm"]).reshape(-1, 2)
                yp = np.sort(xp[xp[:, 0] > 0, 1])
                drifts.append(float(np.median(yp - SLOT_Y)) if r["predicted_count"] == 10 and len(yp) == 5 else None)
            d0, d1 = drifts
            dy = d1 - d0 if d0 is not None and d1 is not None else None
            ok = dy is not None and abs(d0) <= 5 and abs(d1) > 5 and abs(dy - b["shift_mm"]) <= 3
            pairs.append(dict(seed=seed, true_shift_mm=b["shift_mm"], predicted_drift_mm=drifts,
                              predicted_delta_mm=dy, passed=ok, rows=[a["row"], b["row"]]))
        metrics = dict(
            count_exact=sum(p[0] for p in per_count.values()) / len(rows),
            instance_recall_at_3mm=n_close / n_labels,
            paired_layout_success=sum(x["passed"] for x in pairs) / len(pairs),
        )
        result["splits"][split] = dict(
            metrics=metrics, passed=all(metrics[k] >= v for k, v in PASS.items()),
            num_rows=len(rows), num_scene_groups=len(pairs), per_count_exact=dict(sorted(per_count.items())),
            count_mae=float(np.mean([abs(r["predicted_count"] - r["count"]) for r in scored])),
            center_matched_median_mm=float(np.median(errors)) if errors else None,
            center_matched_p90_mm=float(np.quantile(errors, 0.90)) if errors else None,
            instance_precision_at_3mm=n_close / n_predicted if n_predicted else None,
            close_instances=n_close, label_instances=n_labels, predicted_instances=n_predicted,
            pairs=pairs, rows=scored,
        )
        print(split, metrics, "pass", result["splits"][split]["passed"], flush=True)
    write_new(out / "perception_report.json", result)


def model_smoke(out, device):
    import torch

    from roboloop.common import use_vendor
    from roboloop.data import register_a3
    from roboloop.dino_reki import CAMERAS, DinoEncoder, SpatialRekiVLA

    use_vendor()
    from reki import RekiPolicy
    from reki.data.robotics.registry import DATASETS

    register_a3()
    DATASETS["public100"] = DATASETS["a3"]
    assert sha256(BASE_CHECKPOINT / "model.safetensors") == BASE_SHA256
    reki = RekiPolicy.from_pretrained(BASE_CHECKPOINT, device=device, use_ema=False, compile=False)
    reki.policy.requires_grad_(False)
    encoder = DinoEncoder.from_weights(storage() / WEIGHTS)
    head = trained_head(out, device)
    model = SpatialRekiVLA(reki, encoder, head)
    fixtures = ((41003, 0, 0), (41003, 200, 5), (41002, 440, 10), (41003, 440, 10))
    cases = []
    for seed, frame, reference in fixtures:
        rgb, state = historical_frame(seed, frame)
        images = dict(zip(CAMERAS, rgb, strict=True))
        task = "transfer 10 cookies into target box"
        reki.reset()
        torch.manual_seed(SEED)
        baseline = reki.predict(images=images, state=state, task=task)
        model.reset()
        torch.manual_seed(SEED)
        with_spatial = model.predict(images, state, task)
        model.reset()
        torch.manual_seed(SEED)
        fused = model.predict(images, state, task, fuse=True)
        np.testing.assert_array_equal(baseline, with_spatial.actions)
        np.testing.assert_array_equal(baseline, fused.actions)
        [(n, xy, p)] = decode(with_spatial.spatial)
        cases.append(dict(seed=seed, frame=frame, historical_target_mask_count=reference,
                          predicted_count=n, predicted_xy_mm=xy, uncalibrated_count_confidence=p,
                          action_shape=list(baseline.shape), identically_preserved_actions=True))
        print(seed, frame, "reference count", reference, "predicted", n, "action", baseline.shape, flush=True)
    write_new(out / "reki_smoke.json", dict(
        base_sha256=BASE_SHA256, perception_sha256=sha256(out / "spatial_head.safetensors"),
        cases=cases, note="Historical frame smoke only, not an unseen evaluation. Zero fusion was verified, not trained.",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "render", "encode", "fit", "evaluate", "model_smoke"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.stage == "prepare":
        out.mkdir(exist_ok=False)
        write_new(out / "plan.json", plan())
    else:
        assert read_json(out / "plan.json") == plan(), "Run plan or recipe changed; use a new run directory"
        if args.stage == "render":
            render(out)
        else:
            globals()[args.stage](out, args.device)


if __name__ == "__main__":
    main()
