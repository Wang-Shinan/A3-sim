# DINOv3 x REKI: public100 and tactile pilot

The public100 split is unchanged: 80 train episodes (34,124 frames) and 20 validation
episodes (8,557 frames). All 42,681 frames are encoded in the same three views and
resolution. Only the train episodes update the projector. Validation is held out
of the new projector and action updates, not from the historical 20k teacher.

## Local runs

- `scripts/align_dino_reki_public100.py`: initialize from the 64-frame bridge and
  train three complete passes over the training split. Match the frozen native
  Qwen image tokens before the language stack. Score both bridges on the same
  validation frames; require lower validation relative MSE to continue.
- `scripts/train_dino_reki_public100_touch.py`: freeze DINOv3, the aligned projector,
  Qwen and the original proprioception MLP. Continue the same A3 action expert for
  one pass over complete, non-overlapping one-second demonstration chunks, once
  without force and once with force. Use the same RGB, state, actions, sampling
  noise and update order for both. Overlapping three-frame context windows preserve
  REKI register memory; incomplete chunk tails are excluded.
- Sample actual `20x8` nominal chunks from each continued policy. Train a small
  feedback head per arm using the recorded observations and actions at each step,
  not the sampled flow velocity or future force. The no-force control gets a
  feedback head with the same capacity and proprio inputs.

`observation.force` retains all 18 channels. The tactile expert reads four
causally ordered measurements at the start of a chunk, and the feedback head reads
the same type of window on every 20 Hz control step. Missing readings carry a
validity mask; an actual zero reading is valid. The feedback head changes the left
targets by at most 0.02 rad per joint and 0.06 in normalized gripper opening;
the original environment limits and right-arm hold are unchanged.

The offline feedback check scores native joint/gripper errors both overall and on
post-chunk-start steps with left-finger contact. The paired simulator check uses
the `development.yaml` seeds and the unchanged strict score: no force with
proprio feedback, force at chunk start only, and force at chunk start plus
step-wise feedback. This is a development pilot, not a final benchmark. It uses
recorded demonstrations, not specifically collected contact-recovery trials,
and cannot establish safe real-robot recovery or that the model learned STOP.

## Pilot Results

The bridge encoded 128,043 matched view pairs. On the same 8,557 validation
frames, the relative token MSE fell from 0.22767 with the 64-frame bridge to
0.06913 with the full training split. Each expert then ran 280 updates over
1,678 training chunk starts. Both feedback heads trained on 33,560 replay steps.

On the 4,633 validation steps with left-finger contact after the start of a
chunk, the force-enabled model's error was 0.17586 without step-wise feedback,
0.16733 with the same feedback head but force masked, and 0.13786 with live force
in the feedback input. The no-force expert with proprioceptive feedback scored
0.12136 on the same steps. These are mean absolute action errors scaled by the
per-channel feedback limit, not placement scores. The masked comparison changes
only the feedback input, keeping the force-conditioned nominal chunk fixed.

## Reproduce

Use the existing local REKI dependencies and a GPU lease. Use a new run path for
recipe changes. The bridge cache requires about 55 GiB of local scratch; the
encoders cache only the exact bf16 token bits. A rerun with the same recipe can
skip completed cache shards, bridge epochs and completed training stages.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH=/tmp/roboloop-dino-v3-v0-deps
run="$PWD/storage/runs/dino_reki_public100_touch_v1"
scratch=/tmp/roboloop-dino-public100-touch-v1
lock_root=/workspace/a3_dual_arm_sim/parallel_20k_20261028/evals/.gpu_locks
uuid=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)
lock="$lock_root/$uuid.lock"
test -f "$lock" &&
  CUDA_VISIBLE_DEVICES="$uuid" flock -n "$lock" .venv/bin/python -u \
    scripts/align_dino_reki_public100.py --output "$run/bridge" --scratch "$scratch" &&
  CUDA_VISIBLE_DEVICES="$uuid" flock -n "$lock" .venv/bin/python -u \
    scripts/train_dino_reki_public100_touch.py --alignment "$run/bridge" --output "$run/action"
```

Run receipts are `bridge/plan.json`, `bridge/report.json`, `action/plan.json` and
`action/{no_force,force}/report.json`. The unchanged-score development comparison
is recorded in `action/sim_dev.json`. The saved projector, expert, tactile and
feedback files are weight components tied to the pinned base and DINO hashes,
not independent REKI checkpoints.
