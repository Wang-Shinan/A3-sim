# REKI A3 Course BC

Behavior cloning and inference for the left arm of the A3 MuJoCo cookie-transfer simulator. The policy receives three RGB views, an 8-dimensional joint-and-gripper state, and the instruction `Fill the target box.` It predicts 20 steps of 8-dimensional absolute joint-and-gripper actions. The simulator adapter holds the right arm at its initial joint pose.

The [ModelScope release](https://modelscope.cn/models/PeiDeyu/reki-a3-course-bc-30k-40k) contains both checkpoints and the 4,840 successful training demonstrations used for course BC. The dataset has 4,498,653 frames in 16 LeRobot v3 shards.

| Released EMA | Validation flow loss | Complete successes on the paired 70-episode simulation suite | Score |
| --- | ---: | ---: | ---: |
| 30,000 updates | 0.00096056 | 16/70 | 343/981 |
| 40,000 updates | 0.00093187 | 20/70 | 364/981 |

The simulation results use the fixed 70-episode subset in [benchmark/course_70.json](benchmark/course_70.json). It covers all 22 task configurations. The losses use a separate 400-episode validation set.

## Environment

Use Linux, Python 3.12, an NVIDIA CUDA GPU, and the system FFmpeg 7 shared libraries for TorchCodec. MuJoCo simulation also requires NVIDIA EGL. These commands reproduce the software versions used for the course run.

```bash
git clone https://github.com/yugwl/reki-a3-course-bc.git
cd reki-a3-course-bc
git clone https://github.com/kyutai-labs/reki.git upstream/reki
git -C upstream/reki checkout b2a3393667f3240e9fad4af1bf302a2c08476193
git clone https://github.com/Eter0109/a3_dual_arm_sim.git upstream/a3
git -C upstream/a3 checkout 2c36be484fe4f3eb5abc1c73c03597a887ef68fd

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0 torchcodec==0.10.0
python -m pip install -e upstream/reki -e 'upstream/a3[dataset]' \
  transformers==5.3.0 flash-linear-attention==0.4.2 \
  accelerate==1.15.0 fire==0.7.1 mujoco==3.17.0 modelscope-hub
```

The pinned [REKI training guide](https://github.com/kyutai-labs/reki/blob/b2a3393667f3240e9fad4af1bf302a2c08476193/docs/training.md) also documents the upstream Pixi environment. The course run used a single CUDA process with bfloat16, gradient checkpointing, and an effective batch size of 30.

## Download the assets

```bash
ms-hub download PeiDeyu/reki-a3-course-bc-30k-40k \
  --include 'checkpoint-40000/**' --include 'qwen-config/**' \
  --include 'upload_manifest.json' --local-dir assets
ln -sfn qwen-config assets/Qwen3.5-2B
```

Choose `checkpoint-30000/**` to use the earlier model. Keep `model.safetensors` and `ema.safetensors` together with the JSON, YAML and normalization files. REKI overlays EMA tensors on the base checkpoint.

For training, download and extract the LeRobot shards into a common root.

```bash
ms-hub download PeiDeyu/reki-a3-course-bc-30k-40k \
  --include 'dataset/**' --local-dir assets
mkdir -p data/course-left8
for archive in assets/dataset/shard_*.tar; do
  tar -xf "$archive" -C data/course-left8
done
cp assets/dataset/PREPARED.json data/course-left8/
```

The exported configuration can retrieve the Qwen processor using its public Hugging Face identifier. For offline inference and validation, set `vlm_model_id` in the local checkpoint's `train_config.yaml` to the absolute path of `assets/Qwen3.5-2B`. The pinned REKI version checks that this path contains `Qwen3.5` or `qwen3_5`. For training, pass the path with `--qwen-config`.

## Train

The sampler selects episodes uniformly, then selects an action window uniformly within each episode. The training export records progress, the recipe and inference statistics. The training launcher accepts an optional prepared 400-episode holdout via `--validation`.

```bash
CUDA_VISIBLE_DEVICES=0 python train_course_bc.py \
  --native upstream/reki/scripts/train.py \
  --checkpoint assets/checkpoint-40000 \
  --recipe configs/course_bc.yaml \
  --qwen-config assets/Qwen3.5-2B \
  --dataset data/course-left8 --output runs/course-bc \
  --microbatch 3 --steps 2000
```

This example starts a new 2,000-update run from the released EMA. To continue an existing run, pass `--resume` and optionally `--resume-from /path/to/full/checkpoint`. In that mode `--steps` is the cumulative target. The historical continuation started from the complete 20,000-update checkpoint and ended at 40,000. Resuming it exactly requires that checkpoint's optimizer, scheduler and RNG state. The ModelScope exports are inference and warm-start checkpoints.

`prepare_course_bc.py` converts original dual-arm course recordings to the left-arm format. It accepts the raw shards, the collection plan, and 8D training-only reference statistics. The published training shards are already converted.

## Predict and evaluate

`predict.py` reads an `.npz` observation with RGB uint8 arrays named `camera_top`, `camera_wrist_left`, and `camera_wrist_right`, plus `state` containing eight floats. It writes a `(20, 8)` NumPy action array.

```bash
python predict.py --checkpoint assets/checkpoint-40000 \
  --observation observation.npz --output outputs/actions.npy
```

To run one full closed-loop simulation, select a single GPU by UUID.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python evaluate_course.py --checkpoint assets/checkpoint-40000 \
  --task 2x5 --profile basic --seed 1 --output outputs/case.json
```

Use `--schedule benchmark/course_70.json` in place of the task, profile and seed flags to run the paired suite. The output includes each episode's raw score, nominal maximum, complete-success flag and simulator result.

### Validation losses

`course_validation_metrics.py` evaluates EMA checkpoints on the prepared 400-episode holdout and on matched training windows. The holdout must have a validation `PREPARED.json` and a per-shard episode ledger as generated by the preparation pipeline. Supply an `episode_index.json` with the same schema as [the bundled training index](configs/training_episode_index.json), or retain the original successful rows in each shard's `progress.jsonl`. The training index contains the ordered IDs, task labels and seeds for the released training dataset.

```bash
CUDA_VISIBLE_DEVICES=0 python course_validation_metrics.py \
  --run runs/course-bc --base assets/checkpoint-40000 \
  --training data/course-left8 --validation data/validation-left8 --steps 2000
```

## Upstream projects and weights

This repository wraps [Kyutai REKI](https://github.com/kyutai-labs/reki) and [A3 Dual-Arm Sim](https://github.com/Eter0109/a3_dual_arm_sim). The released checkpoint weights retain the upstream [CC BY-NC-SA 4.0 license](https://huggingface.co/kyutai/reki-2b).
