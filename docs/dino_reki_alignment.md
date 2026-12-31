# DINOv3 x REKI: stage 1

`install_dino_vision` replaces the native visual tower and image preprocessor on an
eager A3 REKI policy. It retains the native three-camera order, camera role tokens,
64 image tokens per view, MRoPE positions, register memory, state normalization, and
`20x8` action interface. The old visual tower generates training targets only; it
is not part of the installed policy. The default `RekiA3Policy` is unchanged.

## Local run

`scripts/probe_dino_reki_alignment.py` uses the pinned public100 Parquet, native A3
20k checkpoint, and DINOv3 ViT-S/16 weights. It trains only the FP32 projector:
160 updates on 64 frames from 8 episodes, with 32 frames from 4 other episodes
held out of projector fitting. The teacher had previously trained on public100,
including the bridge-dev episodes. The objective is same-frame, same-view MSE
against the original vision tower's 2D tokens **before** the language stack.

Artifacts are under `storage/probes/dino_reki_bridge_v1_20261119_r2/`:

- `plan.json`: the source hashes, episode/frame IDs, seed and optimizer recipe.
- `projector.safetensors`: the bridge weights only, not a standalone checkpoint.
- `report.json`: relative image-token MSE on bridge-dev fell from 1.47466 to
  0.20517. Token IDs and MRoPE positions were unchanged. Three consecutive
  held-out observations 1 s apart produced finite `20x8` actions. Native packed
  flow-matching backward produced a finite, nonzero projector gradient
  (L2 norm 0.05676) and no frozen parameter gradients. No action optimizer
  update was taken.

To rerun from the repository root with the local dependencies:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/tmp/roboloop-dino-v3-v0-deps
lock_dir=/workspace/a3_dual_arm_sim/parallel_20k_20261028/evals/.gpu_locks
uuid=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$uuid" flock -n "$lock_dir/$uuid.lock" \
  .venv/bin/python -u scripts/probe_dino_reki_alignment.py \
  --output "$PWD/storage/probes/dino_reki_bridge_v1_repeat"
```

## Next stage

The metrics check the interface and teacher alignment, not closed-loop parity,
slot perception on the original three views, or contact recovery. Train the bridge
and expert on synchronized action demonstrations with DINOv3 and Qwen weights
frozen but a live action-loss gradient to the bridge. Compare against original
REKI using the same cameras, action training data and held-out evaluation scenes.
Test slot geometry separately from target-box count before deciding whether to
unfreeze DINOv3's last blocks. The spatial and tactile inputs and STOP decision
are not integrated into this policy yet.
