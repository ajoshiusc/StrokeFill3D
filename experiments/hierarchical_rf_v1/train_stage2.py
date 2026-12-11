"""Train a 2 mm 3D RF refinement stage conditioned on a 4 mm RF prior."""

from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next((p for p in HERE.parents if (p / "src" / "strokefill3d").is_dir()),
                    HERE.parents[1])
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from context_flow import build_model as build_coarse, coords_from_origin, sample as sample_coarse
from strokefill3d.normal_prior.core import make_prior
from strokefill3d.normal_prior.core import coordinate_maps
from intensity_augment import augment_uint8


CTX = 192
ORIGIN = np.array([-98, -134, -72], dtype=np.float32)
DATA_ROOT = Path(os.environ.get("STROKEFILL_DATA_ROOT", "data"))
RUN_ROOT = Path(os.environ.get("STROKEFILL_HIER_RUN", "runs/hierarchical_rf_v1"))
DEFAULT_BANK = Path(os.environ.get("STROKEFILL_HIER_BANK", DATA_ROOT / "hierarchical_rf_v1_bank"))
DEFAULT_COARSE = RUN_ROOT / "coarse" / "best.pt"
DEFAULT_RUN = RUN_ROOT / "stage2"
DOMAINS = ("atlas", "arc", "epibios", "episurg")
MODEL_CONFIG = {
    "spatial_dims": 3,
    "in_channels": 7,
    "out_channels": 1,
    "channels": [8, 16, 24, 32],
    "num_res_blocks": 1,
    "attention_levels": [False, False, True, True],
    "num_head_channels": [0, 0, 8, 8],
    "norm_num_groups": 8,
    "use_flash_attention": True,
    "activation_checkpointing": True,
}


def crop(array, center, fill):
    lo = np.asarray(center, dtype=int) - CTX // 2
    hi = lo + CTX
    src_lo = np.maximum(lo, 0)
    src_hi = np.minimum(hi, array.shape)
    dst_lo = src_lo - lo
    out = np.full((CTX,) * 3, fill, dtype=array.dtype)
    dst = tuple(slice(int(a), int(a + b - c)) for a, b, c in zip(dst_lo, src_hi, src_lo))
    src = tuple(slice(int(a), int(b)) for a, b in zip(src_lo, src_hi))
    out[dst] = array[src]
    return out, lo


def load_groups(bank_root, split):
    directory = Path(bank_root) / split
    rows = json.loads((directory / "manifest.json").read_text())
    return directory, {d: [r for r in rows if r["domain"] == d] for d in DOMAINS}


def batch_example(rng, device, directory, groups, row=None, augment=True):
    if row is None:
        domain = DOMAINS[int(rng.integers(len(DOMAINS)))]
        row = groups[domain][int(rng.integers(len(groups[domain])))]
    volume = np.load(directory / row["file"], mmap_mode="r")
    raw, labels = volume[0], volume[1]
    bit = 1 << (int(rng.integers(len(row["counts"]))) + 1)
    mask = (labels & bit) != 0
    points = np.argwhere(mask)
    center = np.rint((points.min(0) + points.max(0)) / 2).astype(int)
    raw, lo = crop(raw, center, 0)
    if augment:
        raw = augment_uint8(raw, rng)
    mask, _ = crop(mask, center, False)
    hidden, _ = crop((labels & 1) != 0, center, True)
    hidden |= mask
    target = torch.from_numpy(raw.astype(np.float32) / 127.5 - 1)[None, None].to(device)
    mask1 = torch.from_numpy(mask.astype(np.float32))[None, None].to(device)
    hidden1 = torch.from_numpy(hidden.astype(np.float32))[None, None].to(device)
    valid1 = 1 - hidden1

    target2 = F.avg_pool3d(target, 2, 2)
    mask2 = F.max_pool3d(mask1, 2, 2) > 0
    hidden2 = F.max_pool3d(hidden1, 2, 2) > 0
    visible2 = F.avg_pool3d(target * valid1, 2, 2) / F.avg_pool3d(valid1, 2, 2).clamp_min(0.05)
    visible2 = torch.where(hidden2, 0, visible2)

    target4 = F.avg_pool3d(target, 4, 4)
    mask4 = F.max_pool3d(mask1, 4, 4) > 0
    hidden4 = F.max_pool3d(hidden1, 4, 4) > 0
    visible4 = F.avg_pool3d(target * valid1, 4, 4) / F.avg_pool3d(valid1, 4, 4).clamp_min(0.05)
    visible4 = torch.where(hidden4, 0, visible4)
    origin = torch.as_tensor(ORIGIN + lo, dtype=torch.float32, device=device)[None]
    coords4 = coords_from_origin(origin[0].cpu().numpy(), (48,) * 3, spacing=4, device=device)[None]
    coarse = sample_coarse(
        COARSE_MODEL, visible4, hidden4, mask4, coords4,
        seed=int(rng.integers(1, 2**31 - 1)), steps=12, readout=0.75,
    )
    center4 = coarse[..., 12:36, 12:36, 12:36]
    center2 = F.interpolate(center4, size=(48,) * 3, mode="trilinear", align_corners=False)
    guide2 = visible2.clone()
    guide2[..., 24:72, 24:72, 24:72] = center2
    coords2 = coordinate_maps(origin, (96,) * 3, 2)
    return target2, visible2, mask2.float(), guide2, coords2, row["subject"]


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


@torch.inference_mode()
def validate(model, directory, groups, val_examples, device, seed):
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    scores = []
    per_domain = max(1, val_examples // len(DOMAINS))
    model.eval()
    for domain in DOMAINS:
        rows = groups[domain]
        if not rows:
            raise RuntimeError(f"Validation domain has no subjects: {domain}")
        order = rng.permutation(len(rows))[:per_domain]
        for idx in order:
            target, visible, mask, guide, coords, _ = batch_example(
                rng, device, directory, groups, rows[int(idx)], augment=False
            )
            noise = torch.randn(target.shape, generator=generator, device=device)
            t = target.new_full((1,), 0.75)
            state = torch.where(mask.bool(), 0.25 * noise + 0.75 * target, visible)
            with torch.autocast("cuda", dtype=torch.float16):
                clean = model(torch.cat([state, visible, mask, coords, guide], 1), t * 1000).float()
            scores.append(float(masked_mean((clean - target).abs(), mask)))
    return {"masked_mae_t075": float(np.mean(scores)), "subjects": len(scores)}


def atomic_checkpoint(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(steps, seed, run_dir, bank_root, coarse_ckpt, resume, validate_every, val_examples):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Hierarchical RF training requires CUDA")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train_dir, train_groups = load_groups(bank_root, "train")
    val_dir, val_groups = load_groups(bank_root, "val")
    coarse_saved = torch.load(coarse_ckpt, map_location="cpu", weights_only=True)
    global COARSE_MODEL
    COARSE_MODEL = build_coarse().to(device).eval()
    COARSE_MODEL.load_state_dict(coarse_saved["state"])
    COARSE_MODEL.requires_grad_(False)
    model = make_prior(MODEL_CONFIG).to(device).train()
    ema = make_prior(MODEL_CONFIG).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=3e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    first_step, best, history = 1, float("inf"), []
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        first_step = int(saved["step"]) + 1
        best = float(saved.get("best", best))
        history = saved.get("history", [])
        print(f"resume step={first_step}", flush=True)
    start = time.time()
    for step in range(first_step, steps + 1):
        target, visible, mask, guide, coords, _ = batch_example(rng, device, train_dir, train_groups)
        t = torch.rand(1, device=device) * 0.90 + 0.03
        noise = torch.randn_like(target)
        state = torch.where(mask.bool(), (1 - t[:, None, None, None, None]) * noise + t[:, None, None, None, None] * target, visible)
        with torch.autocast("cuda", dtype=torch.float16):
            clean = model(torch.cat([state, visible, mask, coords, guide], 1), t * 1000)
        clean = clean.float()
        velocity = (clean - state) / (1 - t[:, None, None, None, None]).clamp_min(0.05)
        loss = masked_mean((velocity - target + noise).square(), mask)
        loss = loss + 0.15 * masked_mean((clean - target).abs(), mask)
        grad_loss = target.new_zeros(())
        for axis in (2, 3, 4):
            td, cd = target.diff(dim=axis), clean.diff(dim=axis)
            m0 = mask.narrow(axis, 0, mask.shape[axis] - 1)
            m1 = mask.narrow(axis, 1, mask.shape[axis] - 1)
            grad_loss = grad_loss + masked_mean((td - cd).abs(), torch.maximum(m0, m1))
        loss = loss + 0.08 * grad_loss / 3
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at {step}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.01)
        if step % 50 == 0 or step == first_step or step == steps:
            print(f"step={step}/{steps} loss={float(loss.detach()):.5f} elapsed_min={(time.time()-start)/60:.1f}", flush=True)
        if step % validate_every == 0 or step == steps:
            metrics = validate(ema, val_dir, val_groups, val_examples, device, 44000)
            history.append({"step": step, **metrics})
            score = metrics["masked_mae_t075"]
            if score < best:
                best = score
                best_payload = {"step": step, "model": ema.state_dict(), "model_config": MODEL_CONFIG,
                                "coarse_checkpoint": str(coarse_ckpt), "validation": metrics,
                                "rf": "3d_hierarchical_2mm_v1"}
                atomic_checkpoint(run_dir / "best.pt", best_payload)
            payload = {"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                       "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                       "scheduler": scheduler.state_dict(), "numpy_rng": rng.bit_generator.state,
                       "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                       "best": best, "history": history, "model_config": MODEL_CONFIG,
                       "coarse_checkpoint": str(coarse_ckpt), "validation": metrics,
                       "rf": "3d_hierarchical_2mm_v1"}
            atomic_checkpoint(run_dir / "latest.pt", payload)
            (run_dir / "validation.json").write_text(json.dumps(history, indent=2))
            print("validation", json.dumps(history[-1]), "best", best, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--coarse-checkpoint", type=Path, default=DEFAULT_COARSE)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--val-examples", type=int, default=32)
    args = parser.parse_args()
    train(args.steps, args.seed, args.run_dir, args.bank_root, args.coarse_checkpoint,
          args.resume, args.validate_every, args.val_examples)
