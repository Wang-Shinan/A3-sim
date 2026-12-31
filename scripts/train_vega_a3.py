"""Train the VEGA objective with OpenVLA-OFT on A3 absolute joint chunks."""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vega_a3_data import A3Replay, CHUNK, DIM, SOURCES, file_sha, publish_json, read_json

BASE_REV = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
TEACHER_REV = "f52f1f99818cc15718933d3fe6d4bef4d96ada78"
TEACHER_SHA = "8709de2a942cd9ed455a2289d3ee91897039846aa1fcfe30c80200921b45416e"
TEACHER_FILE = "dinov2_base_finetuned.pth"
WEIGHT_FILES = {
    "model-00001-of-00003.safetensors": "10d8636256018712c5e5c823d12e22b5797f99bb721bd123bf6bf2379892be85",
    "model-00002-of-00003.safetensors": "2050b14f21d48904d269f48d5a980fecea87cd7b36641d9b0f015e72d1fe216a",
    "model-00003-of-00003.safetensors": "ea65305a1577f36f721965bf84c8caec0a948ce7ce84d754701637376c531fef",
}
BF16, CAMERA_COUNT, ALIGNMENT_WEIGHT = torch.bfloat16, 3, 0.1


def assets(root, *, verify):
    base, teacher = root / "weights/openvla-7b", root / "weights/fit3d" / TEACHER_FILE
    index = read_json(base / "model.safetensors.index.json")
    if set(index["weight_map"].values()) != WEIGHT_FILES.keys():
        raise ValueError("OpenVLA weight index differs from the pinned checkpoint")
    files = {str(base / f): digest for f, digest in WEIGHT_FILES.items()}
    files[str(teacher)] = TEACHER_SHA
    if verify:
        for path, digest in files.items():
            if file_sha(Path(path)) != digest:
                raise ValueError(f"Weight SHA256 mismatch: {path}")
        publish_json(root / "provenance/weights-verified.json", files)
    elif read_json(root / "provenance/weights-verified.json") != files:
        raise ValueError("Weight receipt does not match the training plan")
    return base, teacher


def openvla_components(base):
    import prismatic.vla.constants as constants
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    # The upstream defaults refer to LIBERO, Bridge and ALOHA, which have different action contracts.
    constants.ACTION_DIM = constants.PROPRIO_DIM = DIM
    constants.NUM_ACTIONS_CHUNK = CHUNK
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
    from prismatic.models.projectors import ProprioProjector

    config = OpenVLAConfig.from_pretrained(base, local_files_only=True)
    config.text_config.use_cache = False
    config._attn_implementation = "sdpa"
    vla, loading = OpenVLAForActionPrediction.from_pretrained(
        base, config=config, local_files_only=True, torch_dtype=BF16, low_cpu_mem_usage=True,
        output_loading_info=True, attn_implementation="sdpa",
    )
    if any(loading[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete base weights: {loading}")
    lora = LoraConfig(r=32, lora_alpha=16, lora_dropout=0, target_modules="all-linear",
                      init_lora_weights="gaussian")
    vla = get_peft_model(vla, lora).base_model.model
    old_vision = vla.vision_backbone
    vla.vision_backbone = FiLMedPrismaticVisionBackbone(old_vision, llm_dim=vla.llm_dim)
    vla.vision_backbone.set_num_images_in_input(CAMERA_COUNT)
    vla.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    processor = PrismaticImageProcessor.from_pretrained(base, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if tokenizer.pad_token_id is None:
        raise ValueError("The pinned OpenVLA tokenizer must contain its padding token")
    dino_indices = [i for i, name in enumerate(config.timm_model_ids) if "dinov2" in name]
    if len(dino_indices) != 1 or config.image_sizes != [224, 224] or not config.use_fused_vision_backbone:
        raise ValueError("Unexpected base vision tower layout")
    action_head = L1RegressionActionHead(input_dim=vla.llm_dim, hidden_dim=vla.llm_dim, action_dim=DIM)
    proprio = ProprioProjector(llm_dim=vla.llm_dim, proprio_dim=DIM)
    return vla, action_head, proprio, dino_indices[0], processor, tokenizer


def load_teacher(weights):
    import timm

    teacher = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0,
                                dynamic_img_size=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    teacher.load_state_dict(state, strict=True)
    if teacher.embed_dim != 768:
        raise ValueError("Expected the released FiT3D ViT-B teacher")
    return teacher.to(BF16).eval().requires_grad_(False)


class VegaA3(nn.Module):
    def __init__(self, vla, action_head, proprio, dino_index, teacher, alignment_weight):
        super().__init__()
        self.vla = vla
        self.action_head = action_head
        self.proprio = proprio
        self.dino_index = dino_index
        self.teacher = teacher
        self.alignment_weight = alignment_weight
        # The published FiT3D ViT-B has width 768. VEGA reports a 1024-wide teacher.
        self.alignment = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 768), nn.GELU(), nn.Linear(768, 768))
        for layer in self.alignment:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def dino_student(self):
        visual = self.vla.vision_backbone.vision_backbone
        return (visual.featurizer, visual.fused_featurizer)[self.dino_index]

    def unconditioned_patches(self, pixels):
        dino = self.dino_student()
        features = dino.norm_pre(dino.patch_drop(dino._pos_embed(dino.patch_embed(pixels))))
        for layer in dino.blocks[:-1]:
            features = layer.block(features)
        return features[:, dino.num_prefix_tokens:]

    def alignment_loss(self, pixels):
        images = pixels.reshape(-1, CAMERA_COUNT, 6, 224, 224)
        start = 3 * self.dino_index
        rgb = images[:, :, start:start + 3].flatten(0, 1).contiguous()
        student = checkpoint(self.unconditioned_patches, rgb, use_reentrant=False)
        with torch.no_grad():
            target = self.teacher.forward_features(rgb)[:, self.teacher.num_prefix_tokens:]
        projected = self.alignment(student)
        if projected.shape != target.shape or projected.shape[1:] != (256, 768):
            raise ValueError(f"Patch correspondence differs: {projected.shape} vs {target.shape}")
        return (1 - F.cosine_similarity(projected.float(), target.float(), dim=-1)).mean()

    def predict(self, pixels, input_ids, prompt_mask, state):
        embed = self.vla.get_input_embeddings()(input_ids)
        mask = prompt_mask.unsqueeze(-1)
        text_mean = (embed.float() * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        projected = self.vla._process_vision_features(pixels, text_mean.to(embed.dtype), True)
        projected = self.vla._process_proprio_features(projected, state, self.proprio)
        # OFT decodes all zero action slots in parallel, using their position embeddings.
        empty_actions = embed.new_zeros(embed.size(0), CHUNK * DIM, embed.size(-1))
        inputs = torch.cat((embed, empty_actions), dim=1)
        attention = F.pad(prompt_mask, (0, CHUNK * DIM), value=True)
        inputs, attention = self.vla._build_multimodal_attention(inputs, projected, attention)
        positions = (attention.long().cumsum(-1) - 1).clamp(min=0)
        hidden = self.vla.language_model.model(
            inputs_embeds=inputs, attention_mask=attention, position_ids=positions, use_cache=False, return_dict=True,
        ).last_hidden_state
        return self.action_head.predict_action(hidden[:, -CHUNK * DIM:].contiguous())

    def forward(self, pixels, input_ids, prompt_mask, state, actions):
        predicted = self.predict(pixels, input_ids, prompt_mask, state)
        action = F.l1_loss(predicted.float(), actions.float())
        geometry = self.alignment_loss(pixels)
        return action + self.alignment_weight * geometry, action, geometry


def prepare_batch(examples, processor, tokenizer, augment, device):
    images = torch.stack([
        torch.cat([processor.apply_transform(augment(image)) for image in e["images"]]) for e in examples
    ])
    visual = images.to(device=device, dtype=BF16)
    prompts = [f"In: What action should the robot take to {e['task'].strip().lower().rstrip('.')}?\nOut:"
               for e in examples]
    text = tokenizer(prompts, padding=True, return_tensors="pt")
    states = torch.from_numpy(np.stack([e["state"] for e in examples])).to(device=device, dtype=BF16)
    actions = torch.from_numpy(np.stack([e["actions"] for e in examples])).to(device=device)
    return visual, text.input_ids.to(device), text.attention_mask.to(device).bool(), states, actions


def assignments(replay, steps, batch, seed):
    if steps <= 3:
        return list(SOURCES[:steps])
    public_anchors = replay.manifest["sources"]["public100"]["usable_anchors"]
    public_steps = min(steps // 2, math.ceil(public_anchors / batch))
    layout_steps = steps - public_steps
    source_list = (["public100"] * public_steps + ["2x5"] * (layout_steps // 2)
                   + ["2x10"] * (layout_steps - layout_steps // 2))
    np.random.default_rng(seed).shuffle(source_list)
    return source_list


def save_checkpoint(output, step, model, optimizer, recipe):
    final = output / f"checkpoint-{step:05d}"
    pending = Path(tempfile.mkdtemp(prefix=f".{final.name}-", dir=output))
    trainable = {name: p.detach().to("cpu", copy=True).contiguous()
                 for name, p in model.named_parameters() if p.requires_grad}
    weights = pending / "trainable.safetensors"
    save_file(trainable, weights)
    state = pending / "optimizer.pt"
    torch.save(dict(optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(), python_rng=random.getstate()), state)
    files = {}
    for path in (weights, state):
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        files[path.name] = file_sha(path)
    publish_json(pending / "training_state.json", dict(
        step=step, recipe_sha256=file_sha(recipe), files=files,
        job_id=os.environ.get("ROBOLOOP_VEGA_JOB_ID", "interactive"),
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
    ))
    pending.rename(final)
    print(f"Published checkpoint {final}", flush=True)


def resume(output, model, optimizer, recipe):
    checkpoints = sorted(p for p in output.glob("checkpoint-*") if p.is_dir())
    if not checkpoints:
        return 0
    path = checkpoints[-1]
    receipt = read_json(path / "training_state.json")
    if receipt["recipe_sha256"] != file_sha(recipe):
        raise ValueError("Checkpoint was created from a different training recipe")
    for name, expected in receipt["files"].items():
        if file_sha(path / name) != expected:
            raise ValueError(f"Checkpoint verification failed: {path / name}")
    values = load_file(path / "trainable.safetensors")
    expected = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if values.keys() != expected.keys():
        raise ValueError("Trainable weights differ from the resume checkpoint")
    with torch.no_grad():
        for name, value in values.items():
            expected[name].copy_(value)
    state = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["python_rng"])
    print(f"Resumed {path}", flush=True)
    return receipt["step"]


def train(args):
    from transformers import __version__ as transformers_version
    from torchvision.transforms import ColorJitter, Compose, RandomResizedCrop

    if transformers_version != "4.40.1":
        raise ValueError(f"Use the pinned OFT attention fork, found transformers {transformers_version}")
    root, output = args.root.resolve(), args.output.resolve()
    index = root / "provenance/dataset_index.json"
    base, teacher_path = assets(root, verify=False)
    output.mkdir(parents=True, exist_ok=True)
    if args.batch < 1 or args.microbatch < 1 or args.batch % args.microbatch:
        raise ValueError("Batch size must be divisible by the microbatch size")
    settings = dict(
        base=str(base), base_revision=BASE_REV, teacher=str(teacher_path), teacher_revision=TEACHER_REV,
        teacher_sha256=TEACHER_SHA, teacher_width=768, vega_reported_teacher_width=1024,
        action_shape=[CHUNK, DIM], dataset_index=str(index), dataset_index_sha256=file_sha(index),
        dataset_sources=list(SOURCES), sampling="file-local proportional sampling covering every eligible Parquet",
        effective_batch=args.batch, microbatch=args.microbatch, total_steps=args.steps, seed=args.seed,
        alignment_loss="penultimate pre-FiLM student DINOv2 to final FiT3D patches, cosine",
        alignment_weight=ALIGNMENT_WEIGHT, action_loss="OpenVLA-OFT parallel L1 regression",
        image_augmentation=dict(square_crop_scale=[0.9, 1.0], brightness=0.2, contrast=0.2,
                                saturation=0.2, hue=0.05),
        lora_r=32, adamw_lr=args.lr, lr_drop_at=math.ceil(args.steps / 2), lr_after_drop=args.lr / 10,
        checkpoint_interval=args.save_every, source_sha256=file_sha(Path(__file__)),
        torch=str(torch.__version__), transformers=transformers_version,
    )
    recipe = output / "training_recipe.json"
    if recipe.exists():
        if settings != read_json(recipe):
            raise ValueError("Choose a new output for changed training settings")
    else:
        publish_json(recipe, settings)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    replay = A3Replay(index)
    sources = assignments(replay, args.steps, args.batch, args.seed)
    selections = {source: replay.schedule(source, sources.count(source) * args.batch, args.seed + i + 1)
                  for i, source in enumerate(SOURCES)}
    sampling = {
        source: dict(draws=len(rows), distinct_anchors=len(set(rows)), source_files=len(replay.groups[source]),
                     selected_files=len({file for file, row in rows}))
        for source, rows in selections.items()
    }
    if args.steps == 20000:
        if any(item["selected_files"] != item["source_files"] for item in sampling.values()):
            raise ValueError("The training budget did not select from every indexed Parquet")
        if sampling["public100"]["distinct_anchors"] != replay.manifest["sources"]["public100"]["usable_anchors"]:
            raise ValueError("The training budget must give every Public100 anchor one draw")
    publish_json(output / "sampling.json", sampling)
    vla, action, proprio, dino, processor, tokenizer = openvla_components(base)
    augment = Compose([RandomResizedCrop(256, scale=(0.9, 1.0), ratio=(1.0, 1.0)),
                       ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)])
    model = VegaA3(vla, action, proprio, dino, load_teacher(teacher_path), ALIGNMENT_WEIGHT).to(device).train()
    model.teacher.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    for param in params:
        if param.dtype != torch.float32:
            param.data = param.data.float()
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True)
    start = resume(output, model, optimizer, recipe)
    if start > args.steps:
        raise ValueError("Resume checkpoint exceeds the planned optimizer-step target")
    watched = next((p for n, p in model.dino_student().named_parameters()
                    if p.requires_grad and n.startswith("blocks.0.") and "lora_B" in n), None)
    if watched is None:
        raise ValueError("The VEGA objective requires trainable DINOv2 LoRA weights")
    cursors = {source: sources[:start].count(source) * args.batch for source in SOURCES}
    timed = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        source = sources[step - 1]
        cursor = cursors[source]
        for group in optimizer.param_groups:
            group["lr"] = args.lr if step <= settings["lr_drop_at"] else args.lr / 10
        optimizer.zero_grad(set_to_none=True)
        total = np.zeros(3)
        batches = args.batch // args.microbatch
        for offset in range(cursor, cursor + args.batch, args.microbatch):
            selected = selections[source][offset:offset + args.microbatch]
            rows = [replay.example(source, item) for item in selected]
            with torch.autocast(device_type="cuda", dtype=BF16):
                batch = prepare_batch(rows, processor, tokenizer, augment, device)
                loss, imitation, geometry = model(*batch)
            if step == 1 and offset == cursor:
                probe = torch.autograd.grad(geometry, watched, retain_graph=True)[0]
                if not torch.isfinite(probe).all() or float(probe.norm()) == 0:
                    raise RuntimeError("Geometry loss failed to reach the student's visual LoRA")
                print(f"GEOMETRY_GATE lora_gradient_l2={float(probe.norm()):.8f}", flush=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite VEGA loss at step {step}")
            (loss / batches).backward()
            total += [v.detach().float().item() / batches for v in (loss, imitation, geometry)]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        cursors[source] += args.batch
        if step % 25 == 0 or step <= 3 or step == args.steps:
            print(f"STEP {step}/{args.steps} source={source} loss={total[0]:.6f} action={total[1]:.6f} "
                  f"geometry={total[2]:.6f} norm={float(norm):.5f} elapsed_s={time.monotonic()-timed:.1f} "
                  f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(output, step, model, optimizer, recipe)
    publish_json(output / "complete.json", dict(step=args.steps, sources=cursors,
                  job_id=os.environ.get("ROBOLOOP_VEGA_JOB_ID", "interactive")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=20261126)
    options = parser.parse_args()
    if options.verify_weights:
        assets(options.root.resolve(), verify=True)
    else:
        if not options.output or options.steps < 1 or options.save_every < 1:
            parser.error("Training requires an output directory and positive step counts")
        train(options)
