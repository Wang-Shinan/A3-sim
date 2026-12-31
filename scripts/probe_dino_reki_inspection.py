"""Fit and check a DINO pixel readout in a new, calibrated A3 inspection view."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from probe_dino_reki import (
    ARCHIVE,
    BASE_CHECKPOINT,
    BASE_SHA256,
    MODEL_ID,
    RGB_KEYS,
    SLOT_Y,
    WEIGHTS,
    read_json,
    sha256,
    storage,
    write_new,
)

SIZE, STRIDE = 512, 4
GRID = SIZE // STRIDE
SEED = 417519
SCENES = {"train": (616100, 40), "dev": (616250, 12), "test": (616350, 24)}
LAYOUTS = [(("aligned" if n == 10 else "partial"), n) for n in range(12)] + [("shifted", 10)]
UPDATE_COUNT, BATCH_SIZE = 725, 12
THRESHOLDS = (0.12, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
PASS = {"count_exact": 0.90, "instance_recall_at_3mm": 0.90, "paired_layout_success": 0.90}
LOOKAT = [0.095, 0.100, 0.784]


def plan():
    return dict(
        recipe_sha256=sha256(Path(__file__)), encoder=MODEL_ID,
        splits={k: list(range(lo, lo + n)) for k, (lo, n) in SCENES.items()},
        scope="Static upright placements viewed by a dedicated 512x512 overhead RGB camera; no arm rollout.",
        camera=dict(lookat=LOOKAT, distance_m=0.22, elevation_deg=-90, azimuth_deg=90),
        layout_counts=[list(x) for x in LAYOUTS], paired_row_shift_mm=6, train_seed=SEED, batch=BATCH_SIZE,
        updates=UPDATE_COUNT,
        lr=0.001, threshold_grid=list(THRESHOLDS), acceptance=PASS,
        calibration="Choose peak threshold on dev by count accuracy, then recall@3mm, then nearest 0.5.",
        labels="Physical visible cookies and outer box rim corners; no masks or geometry at inference.",
    )


def project(h, xy):
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    q = np.c_[xy, np.ones(len(xy))] @ h.T
    return q[:, :2] / q[:, 2:]


def plane(camera, z):
    pos, up, forward = camera.pos, camera.up, camera.forward
    unit = np.stack([np.cross(forward, up), up, forward])
    span = camera.frustum_top - camera.frustum_bottom
    f = SIZE * camera.frustum_near / span
    k = np.array([[f, 0, SIZE * (0.5 - camera.frustum_center / span) - 0.5],
                  [0, -f, SIZE * camera.frustum_top / span - 0.5], [0, 0, 1]])
    h = k @ unit @ np.array([[1, 0, -pos[0]], [0, 1, -pos[1]], [0, 0, z - pos[2]]])
    return h / h[2, 2]


def layout(seed, env):
    rng = np.random.default_rng(np.random.SeedSequence([seed, SEED]))
    x = np.repeat(np.array([-28.0, 28.0]) + rng.uniform(-2, 2, 2), 5)
    y = np.tile(np.arange(-2, 3) * 6.6, 2) + np.repeat(rng.uniform(-0.55, 0.55, 2), 5)
    y += rng.uniform(-0.08, 0.08, 10)
    nominal = np.c_[x, y]
    perm = rng.permutation(10)
    sign = 1 if seed % 2 == 0 else -1
    for name, n in LAYOUTS:
        xy = nominal.copy()
        if name == "shifted":
            xy[5:, 1] += sign * 6.0
        elif n == 11:
            xy[5:, 1] = np.arange(5) * 6.6 - 16.5
            xy = np.r_[xy, [[x[-1], 16.5]]]
        elif n < 10:
            xy[:, 1] += np.repeat(rng.uniform(-6.5, 6.5, 2), 5)
            xy = xy[perm[:n]]
        assert xy.shape == (n, 2)
        assert np.all(np.abs(xy) + np.asarray(env.COOKIE_HALF_SIZE[:2]) * 1000 < env.TARGET_INNER_HALF_SIZE * 1000)
        yield name, xy, sign * 6.0 if name == "shifted" else 0.0


def render(out, work):
    sys.path.insert(0, str(storage() / ARCHIVE / "source/vendor/a3/src"))
    import mujoco
    from a3_dual_arm_sim.sim.egl_context import make_nvidia_egl_guard
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

    bench = make_cookie_benchmark(task="2x5", profile="advanced", source_column="1")
    bench.config = replace(bench.config, image_width=SIZE, image_height=SIZE)
    env = bench.create_env(render_cameras=False)
    model, data = env.model, env.data
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = LOOKAT
    camera.distance, camera.elevation, camera.azimuth = 0.22, -90.0, 90.0
    options = dict(
        randomize_cookies=True, randomize_boxes=True,
        source_bin_noise_m=bench.source_bin_noise_m, target_bin_noise_m=bench.target_bin_noise_m,
        target_bin_yaw_noise_rad=bench.target_bin_yaw_noise_rad, randomization_profile=bench.profile,
        randomization_settings=bench.randomization_settings,
    )
    rows = sum(n for _, n in SCENES.values()) * len(LAYOUTS)
    rgb_path = work / "rgb.npy"
    if rgb_path.exists() or (out / "labels.json").exists():
        raise FileExistsError(rgb_path)
    rgb = np.lib.format.open_memmap(rgb_path, "w+", dtype=np.uint8, shape=(rows, SIZE, SIZE, 3))
    bodies = np.asarray(env._cookie_bodies[60:71])
    addresses = np.asarray([int(model.jnt_qposadr[i]) for i in env._cookie_joints[60:71]])
    target_addr = int(model.jnt_qposadr[model.joint("target_bin_free").id])
    box_z = env.config.cookie_transfer.target_bin_world_position_m[2]
    z_rim = env.TARGET_WALL_HEIGHT
    z_top = env._target_cookie_center_z + env.COOKIE_HALF_SIZE[2]
    hw, hh = np.asarray(env.config.cookie_transfer.target_bin_half_size_m)
    rim_xy = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    labels, calib = [], None
    try:
        with mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer:
            guard = make_nvidia_egl_guard(renderer)

            def render_camera(c):
                if guard is not None:
                    guard.prepare()
                renderer.update_scene(data, camera=c)
                return guard.read_rgb(renderer) if guard is not None else renderer.render()

            for split, seeds in plan()["splits"].items():
                for seed in seeds:
                    env.reset(seed=seed, options=options)
                    # A known height plane and arbitrary yaw; no motion or labels are inputs.
                    data.qpos[target_addr + 2] = box_z
                    data.qvel[:] = 0
                    mujoco.mj_forward(model, data)
                    origin = data.xpos[env._target_bin_body].copy()
                    rotation = data.xmat[env._target_bin_body].reshape(3, 3).copy()
                    quat = data.xquat[env._target_bin_body].copy()
                    np.testing.assert_allclose(rotation[2], [0, 0, 1], atol=1e-9)
                    rim = (np.c_[rim_xy, np.full(4, z_rim)] @ rotation.T + origin)[:, :2]
                    for name, xy_mm, shift in layout(seed, env):
                        qpos = addresses[:, None] + np.arange(7)[None]
                        hidden = np.c_[np.full(11, 2.0), np.full(11, -1.0), 0.4 + np.arange(11) * 0.05]
                        data.qpos[qpos] = np.c_[hidden, np.tile([1, 0, 0, 0], (11, 1))]
                        xy = xy_mm / 1000
                        pos = np.c_[xy, np.full(len(xy), env._target_cookie_center_z)] @ rotation.T + origin
                        data.qpos[qpos[:len(xy)]] = np.c_[pos, np.tile(quat, (len(xy), 1))]
                        mujoco.mj_forward(model, data)
                        np.testing.assert_allclose(data.xpos[bodies[:len(xy)]], pos, atol=1e-8)
                        idx = len(labels)
                        rgb[idx] = render_camera(camera)
                        assert rgb[idx].std() > 5
                        cam = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
                        h_rim, h_top = plane(cam, box_z + z_rim), plane(cam, box_z + z_top)
                        if calib is None:
                            calib = dict(rim_to_image=h_rim.tolist(), top_to_image=h_top.tolist(),
                                         rim_corners_mm=(rim_xy * 1000).tolist())
                        else:
                            np.testing.assert_allclose(h_top, calib["top_to_image"], atol=1e-8)
                        corners, points = project(h_rim, rim), project(h_top, pos[:, :2])
                        assert ((np.r_[corners, points] >= 8) & (np.r_[corners, points] < SIZE - 8)).all()
                        labels.append(dict(row=idx, split=split, seed=seed, layout=name, count=len(xy),
                                           color=env.randomization_metadata["cookie_color"], shift_mm=shift,
                                           xy_mm=xy_mm.tolist(), corners_px=corners.tolist(), centers_px=points.tolist()))
                        if seed == SCENES["test"][0] and name in ("aligned", "shifted"):
                            import cv2

                            native = np.stack([cv2.resize(render_camera(k), (256, 256), interpolation=cv2.INTER_AREA)
                                               for k in RGB_KEYS])
                            state = env._observation()["observation.state"][:8]
                            with (out / f"fixture_{name}.npz").open("xb") as stream:
                                np.savez_compressed(stream, rgb=native, inspection=rgb[idx], state=state, row=idx)
                print(f"{split}: {len(seeds)} matched scene groups rendered", flush=True)
    finally:
        env.close()
    assert len(labels) == rows and calib
    rgb.flush()
    write_new(out / "calibration.json", calib)
    write_new(out / "labels.json", dict(rows=labels, rgb_sha256=sha256(rgb_path)))


def encode(out, work, device):
    import torch

    from roboloop.dino_reki import DinoEncoder

    rgb_path, feat_path = work / "rgb.npy", work / "patches.npy"
    if feat_path.exists():
        raise FileExistsError(feat_path)
    assert sha256(rgb_path) == read_json(out / "labels.json")["rgb_sha256"]
    rgb = np.load(rgb_path, mmap_mode="r", allow_pickle=False)
    feats = np.lib.format.open_memmap(feat_path, "w+", dtype=np.float16, shape=(len(rgb), 32, 32, 384))
    encoder = DinoEncoder.from_weights(storage() / WEIGHTS, image_size=SIZE).to(device)
    for start in range(0, len(rgb), 12):
        batch = torch.from_numpy(np.array(rgb[start:start + 12])).to(device)
        x = encoder.encode_images(batch)
        assert torch.isfinite(x).all() and x.std().item() > 0
        feats[start:start + len(batch)] = x.half().cpu().numpy()
    feats.flush()
    write_new(out / "encoded.json", dict(patches_sha256=sha256(feat_path), weights_sha256=sha256(storage() / WEIGHTS)))
    print(f"Encoded {len(rgb)} high-resolution images", flush=True)


def feature_data(out, work):
    lab = read_json(out / "labels.json")
    rp, fp = work / "rgb.npy", work / "patches.npy"
    assert sha256(rp) == lab["rgb_sha256"] and sha256(fp) == read_json(out / "encoded.json")["patches_sha256"]
    rgb, patches = [np.load(p, allow_pickle=False, mmap_mode="r") for p in (rp, fp)]
    assert len(rgb) == len(patches) == len(lab["rows"])
    assert all(i == r["row"] for i, r in enumerate(lab["rows"]))
    return rgb, patches, lab["rows"]


def make_targets(rows):
    cells, offsets = [], []
    for i, row in enumerate(rows):
        for c, data in enumerate([row["centers_px"], *[[x] for x in row["corners_px"]]]):
            for pt in data:
                uv = np.asarray(pt) / STRIDE
                x, y = np.floor(uv).astype(int)
                cells.append((i, c, y, x))
                offsets.append(uv - [x, y])
    return np.array(cells, dtype=np.int64), np.array(offsets, dtype=np.float32)


def fit(out, work, device):
    import torch
    from safetensors.torch import save
    from torch.nn import functional as F

    from roboloop.dino_reki import InspectionHead

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(SEED)
    rgb, patches, labels = feature_data(out, work)
    train = [r for r in labels if r["split"] == "train"]
    assert {r["seed"] for r in train} == set(plan()["splits"]["train"])
    idx = [r["row"] for r in train]
    rgb = torch.from_numpy(np.array(rgb[idx])).to(device)
    patches = torch.from_numpy(np.array(patches[idx])).to(device)
    model = InspectionHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    weight_file = out / "inspection_head.safetensors"
    if weight_file.exists():
        raise FileExistsError(weight_file)
    losses = []
    for t in range(UPDATE_COUNT):
        draw = rng.choice(len(train), size=BATCH_SIZE, replace=False)
        index, offsets = make_targets([train[i] for i in draw])
        bi, ci, v, u = torch.from_numpy(index.T.copy()).to(device)
        y = model(patches[draw], rgb[draw])
        target = torch.zeros_like(y.peak_logits)
        for oy in range(-2, 3):
            for ox in range(-2, 3):
                dst = target[bi, ci, v + oy, u + ox]
                target[bi, ci, v + oy, u + ox] = torch.maximum(dst, dst.new_tensor(np.exp(-(ox**2 + oy**2) / 2)))
        p = y.peak_logits.sigmoid()
        pos = -(1 - p).square() * F.logsigmoid(y.peak_logits) * (target == 1)
        neg = -p.square() * F.logsigmoid(-y.peak_logits) * (1 - target).pow(4)
        peak_loss = (pos + neg).sum() / len(index)
        offset_loss = F.l1_loss(y.offsets[bi, ci, :, v, u], torch.from_numpy(offsets).to(device))
        loss = peak_loss + 1.5 * offset_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if t == 0 or (t + 1) % 100 == 0 or t + 1 == UPDATE_COUNT:
            value = float(loss.detach())
            assert np.isfinite(value)
            losses.append([t + 1, value])
            print(f"Inspection head update {t + 1}/{UPDATE_COUNT}: loss={value:.4f}", flush=True)
    with weight_file.open("xb") as stream:
        stream.write(save({k: v.detach().cpu() for k, v in model.state_dict().items()}))
    write_new(out / "fit.json", dict(head_sha256=sha256(weight_file), examples=len(train), losses=losses,
                                    updates=UPDATE_COUNT, action_updates=0, dino_updates=0))


def loaded_head(out, device):
    from safetensors.torch import load_file

    from roboloop.dino_reki import InspectionHead

    p = out / "inspection_head.safetensors"
    assert sha256(p) == read_json(out / "fit.json")["head_sha256"]
    head = InspectionHead()
    head.load_state_dict(load_file(str(p)), strict=True)
    return head.to(device).eval()


def candidates(output):
    import torch
    from torch.nn import functional as F

    heat = output.peak_logits.sigmoid()
    assert torch.isfinite(heat).all() and torch.isfinite(output.offsets).all()
    peaks = (heat == F.max_pool2d(heat, 5, stride=1, padding=2)) & (heat >= THRESHOLDS[0])
    records = []
    for b, row in enumerate(peaks):
        y, x = torch.where(row[0])
        centers = (torch.stack([x, y], dim=1) + output.offsets[b, 0, :, y, x].T) * STRIDE
        corner_weights, indices = heat[b, 1:].flatten(1).max(1)
        corner_y, corner_x = indices // GRID, indices % GRID
        corner_offsets = output.offsets[b, torch.arange(1, 5, device=heat.device), :, corner_y, corner_x]
        corners = (torch.stack([corner_x, corner_y], dim=1) + corner_offsets) * STRIDE
        records.append((centers.cpu().numpy(), heat[b, 0, y, x].cpu().numpy(),
                        corners.cpu().numpy(), corner_weights.cpu().numpy()))
    return records


def read_objects(record, calib, threshold):
    import cv2

    centers, scores, corners, corner_p = record
    xy_px = centers[scores >= threshold]
    rim = np.asarray(calib["rim_corners_mm"], dtype=np.float32)
    if not len(xy_px) or corner_p.min() < 0.2 or not cv2.isContourConvex(corners):
        return len(xy_px), np.empty((0, 2)), corners, xy_px
    h = cv2.getPerspectiveTransform(corners, rim)
    top_to_rim = np.asarray(calib["rim_to_image"]) @ np.linalg.inv(calib["top_to_image"])
    return len(xy_px), project(h @ top_to_rim, xy_px), corners, xy_px


def score(rows, records, calib, threshold, details=False):
    from scipy.optimize import linear_sum_assignment

    near, total, predicted, correct, errors = 0, 0, 0, 0, []
    per_scene, by_count, estimates = defaultdict(dict), defaultdict(lambda: [0, 0]), []
    for row, record in zip(rows, records, strict=True):
        n, xy, corners, xy_px = read_objects(record, calib, threshold)
        xy_true = np.asarray(row["xy_mm"]).reshape(-1, 2)
        d = np.linalg.norm(xy_true[:, None] - xy[None, :], axis=-1)
        i, j = linear_sum_assignment(d)
        e = d[i, j]
        errors.extend(e.tolist())
        near += int((e <= 3).sum())
        total += row["count"]
        predicted += n
        correct += n == row["count"]
        by_count[row["count"]][0] += n == row["count"]
        by_count[row["count"]][1] += 1
        shift = None
        if n == 10 and len(xy) == 10 and len(yp := np.sort(xy[xy[:, 0] > 0, 1])) == 5:
            shift = float(np.median(yp - SLOT_Y))
        per_scene[row["seed"]][row["layout"]] = (shift, row["shift_mm"])
        if details:
            estimates.append(dict(**row, predicted_count=n, xy_pred_mm=xy.tolist(), matched_error_mm=e.tolist(),
                                  centers_pred_px=xy_px.tolist(), corners_pred_px=corners.tolist()))
    pairs = []
    for seed, pair in sorted(per_scene.items()):
        baseline, _ = pair["aligned"]
        shifted, truth = pair["shifted"]
        diff = None if baseline is None or shifted is None else shifted - baseline
        ok = diff is not None and abs(baseline) <= 5 and abs(shifted) > 5 and abs(diff - truth) <= 3
        pairs.append(dict(seed=seed, aligned_mm=baseline, shifted_mm=shifted, delta_mm=diff, true_mm=truth, passed=ok))
    return dict(
        metrics=dict(count_exact=correct / len(rows), instance_recall_at_3mm=near / total,
                     paired_layout_success=sum(x["passed"] for x in pairs) / len(pairs)),
        frames=len(rows), scenes=len(pairs), count_correct=correct, close_instances=near,
        ground_truth_instances=total, precision_at_3mm=near / predicted if predicted else None,
        median_matched_error_mm=float(np.median(errors)) if errors else None,
        p90_matched_error_mm=float(np.quantile(errors, 0.90)) if errors else None,
        per_count_exact=dict(sorted(by_count.items())), pairs=pairs, rows=estimates,
    )


def evaluate(out, work, device):
    import torch

    rgb, feats, labels = feature_data(out, work)
    calib = read_json(out / "calibration.json")
    head = loaded_head(out, device)

    @torch.no_grad()
    def infer(rows):
        pred = []
        for i in range(0, len(rows), 12):
            idx = [r["row"] for r in rows[i:i + 12]]
            values = [torch.from_numpy(np.array(x[idx])).to(device) for x in (feats, rgb)]
            pred.extend(candidates(head(*values)))
        return pred

    dev = [r for r in labels if r["split"] == "dev"]
    assert {r["seed"] for r in dev} == set(plan()["splits"]["dev"])
    dev_pred = infer(dev)
    curve = {t: score(dev, dev_pred, calib, t)["metrics"] for t in THRESHOLDS}
    threshold = max(curve, key=lambda t: (curve[t]["count_exact"], curve[t]["instance_recall_at_3mm"], -abs(t - 0.5)))
    write_new(out / "threshold.json", dict(selected_on="dev only", peak_threshold=threshold, dev_curve=curve))
    test = [r for r in labels if r["split"] == "test"]
    assert {r["seed"] for r in test} == set(plan()["splits"]["test"])
    results = dict(dev=score(dev, dev_pred, calib, threshold, details=True),
                   test=score(test, infer(test), calib, threshold, details=True))
    for name, r in results.items():
        r["passed"] = all(r["metrics"][k] >= v for k, v in PASS.items())
        print(name, r["metrics"], "pass", r["passed"], flush=True)
    write_new(out / "perception_report.json", dict(scope=plan()["scope"], threshold=threshold, splits=results,
                                                  head_sha256=read_json(out / "fit.json")["head_sha256"]))


def model_smoke(out, _work, device):
    import torch

    from roboloop.common import use_vendor
    from roboloop.data import register_a3
    from roboloop.dino_reki import CAMERAS, DinoEncoder, InspectionRekiVLA

    use_vendor()
    from reki import RekiPolicy
    from reki.data.robotics.registry import DATASETS

    register_a3()
    DATASETS["public100"] = DATASETS["a3"]
    assert sha256(BASE_CHECKPOINT / "model.safetensors") == BASE_SHA256
    reki = RekiPolicy.from_pretrained(BASE_CHECKPOINT, device=device, use_ema=False, compile=False)
    reki.policy.requires_grad_(False)
    model = InspectionRekiVLA(reki, DinoEncoder.from_weights(storage() / WEIGHTS, SIZE), loaded_head(out, device))
    task = "transfer 10 cookies into target box"
    threshold = read_json(out / "threshold.json")["peak_threshold"]
    calib = read_json(out / "calibration.json")
    cases = []
    for name in ("aligned", "shifted"):
        path = out / f"fixture_{name}.npz"
        with np.load(path, allow_pickle=False) as d:
            images, state, inspection = dict(zip(CAMERAS, d["rgb"], strict=True)), d["state"], d["inspection"]
        reki.reset()
        torch.manual_seed(SEED)
        base = reki.predict(images=images, state=state, task=task)
        model.reset()
        torch.manual_seed(SEED)
        output = model.predict(images, state, task, inspection_rgb=inspection)
        np.testing.assert_array_equal(base, output.actions)
        n, xy, _, _ = read_objects(candidates(output.spatial)[0], calib, threshold)
        cases.append(dict(case=name, count=n, xy_mm=xy.tolist(), action_shape=list(base.shape),
                          actions_bitwise_equal=True, fixture_sha256=sha256(path)))
    write_new(out / "reki_smoke.json", dict(base_sha256=BASE_SHA256, cases=cases))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "render", "encode", "fit", "evaluate", "model_smoke"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="Scratch directory for RGB and patches")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.stage == "prepare":
        assert not args.output.exists() and not args.work.exists()
        args.output.mkdir()
        args.work.mkdir()
        write_new(args.output / "plan.json", plan())
    else:
        assert read_json(args.output / "plan.json") == plan()
        if args.stage == "render":
            render(args.output, args.work)
        else:
            globals()[args.stage](args.output, args.work, args.device)


if __name__ == "__main__":
    main()
