"""Fine-tune the 1 mm rectified-flow model with generated 2 mm RF guides."""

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
from strokefill3d.normal_prior.core import coordinate_maps, make_prior
from intensity_augment import augment_uint8

CTX = 192
ORIGIN = np.array([-98, -134, -72], dtype=np.float32)
DATA_ROOT = Path(os.environ.get("STROKEFILL_DATA_ROOT", "data"))
RUN_ROOT = Path(os.environ.get("STROKEFILL_HIER_RUN", "runs/hierarchical_rf_v1"))
DEFAULT_BANK = Path(os.environ.get("STROKEFILL_HIER_BANK", DATA_ROOT / "hierarchical_rf_v1_bank"))
DEFAULT_RUN = RUN_ROOT / "stage3"
DEFAULT_COARSE = RUN_ROOT / "coarse" / "best.pt"
DEFAULT_STAGE2 = RUN_ROOT / "stage2" / "best.pt"
BASE_CKPT = Path(os.environ.get("STROKEFILL_BASE_CHECKPOINT", DATA_ROOT / "checkpoints" / "rf96_base.pt"))
DOMAINS = tuple(x for x in os.environ.get("STROKEFILL_DOMAINS", "atlas,arc,epibios,episurg").split(",") if x)


def crop(array, center, fill):
    lo = np.asarray(center, dtype=int) - CTX // 2
    hi = lo + CTX
    src_lo, src_hi = np.maximum(lo, 0), np.minimum(hi, array.shape)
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


@torch.inference_mode()
def make_guide(raw, hidden, lesion, origin, coarse, stage2, rng, device):
    target = torch.from_numpy(raw.astype(np.float32) / 127.5 - 1)[None, None].to(device)
    hidden_t = torch.from_numpy(hidden.astype(np.float32))[None, None].to(device)
    lesion_t = torch.from_numpy(lesion.astype(np.float32))[None, None].to(device)
    valid = 1 - hidden_t
    visible4 = F.avg_pool3d(target * valid, 4, 4) / F.avg_pool3d(valid, 4, 4).clamp_min(0.05)
    hidden4 = F.max_pool3d(hidden_t, 4, 4) > 0
    lesion4 = F.max_pool3d(lesion_t, 4, 4) > 0
    visible4 = torch.where(hidden4, 0, visible4)
    coords4 = coords_from_origin(origin, (48,) * 3, spacing=4, device=device)[None]
    guide4 = sample_coarse(
        coarse, visible4, hidden4, lesion4, coords4,
        seed=int(rng.integers(1, 2**31 - 1)), steps=12, readout=0.75,
    )

    visible2 = F.avg_pool3d(target * valid, 2, 2) / F.avg_pool3d(valid, 2, 2).clamp_min(0.05)
    hidden2 = F.max_pool3d(hidden_t, 2, 2) > 0
    lesion2 = F.max_pool3d(lesion_t, 2, 2) > 0
    visible2 = torch.where(hidden2, 0, visible2)
    guide2 = visible2.clone()
    center4 = guide4[..., 12:36, 12:36, 12:36]
    guide2[..., 24:72, 24:72, 24:72] = F.interpolate(
        center4, size=(48,) * 3, mode="trilinear", align_corners=False
    )
    origin_t = torch.as_tensor(origin, device=device, dtype=torch.float32)[None]
    coords2 = coordinate_maps(origin_t, (96,) * 3, 2)
    state = torch.where(lesion2, torch.randn_like(visible2), visible2)
    for step in range(16):
        t = state.new_full((1,), step / 20)
        with torch.autocast("cuda", dtype=torch.float16):
            clean = stage2(torch.cat([state, visible2, lesion2.float(), coords2, guide2], 1), t * 1000).float()
        if step == 15:
            break
        velocity = (clean - state) / max(1 - step / 20, 0.05)
        state = torch.where(lesion2, state + 0.05 * velocity, visible2)
    pred2 = torch.where(lesion2, clean.clamp(-1, 1), visible2)
    return F.interpolate(pred2[..., 24:72, 24:72, 24:72], size=(96,) * 3,
                          mode="trilinear", align_corners=False)


def batch_example(rng, device, coarse, stage2, bank_dir, groups, row=None, augment=True):
    if row is None:
        domain = DOMAINS[int(rng.integers(len(DOMAINS)))]
        row = groups[domain][int(rng.integers(len(groups[domain])))]
    vol = np.load(bank_dir / row["file"], mmap_mode="r")
    raw0, labels0 = vol[0], vol[1]
    bit = 1 << (int(rng.integers(len(row["counts"]))) + 1)
    lesion0 = (labels0 & bit) != 0
    pts = np.argwhere(lesion0)
    center = np.rint((pts.min(0) + pts.max(0)) / 2).astype(int)
    raw, lo = crop(raw0, center, 0)
    if augment:
        raw = augment_uint8(raw, rng)
    lesion, _ = crop(lesion0, center, False)
    hidden, _ = crop((labels0 & 1) != 0, center, True)
    hidden |= lesion
    origin = ORIGIN + lo
    guide96 = make_guide(raw, hidden, lesion, origin, coarse, stage2, rng, device)

    target = torch.from_numpy(raw[48:144, 48:144, 48:144].astype(np.float32) / 127.5 - 1)[None, None].to(device)
    mask = torch.from_numpy(lesion[48:144, 48:144, 48:144].astype(np.float32))[None, None].to(device)
    hidden1 = torch.from_numpy(hidden[48:144, 48:144, 48:144].astype(np.float32))[None, None].to(device)
    visible = torch.where(hidden1.bool(), 0, target)
    coords = coordinate_maps(torch.as_tensor(origin + 48, device=device, dtype=torch.float32)[None], (96,) * 3, 1)
    return target, visible, mask, guide96, coords, row["subject"]


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


@torch.inference_mode()
def validate(model, coarse, stage2, bank_dir, groups, val_examples, device, seed):
    rng = np.random.default_rng(seed)
    per_domain = max(1, val_examples // len(DOMAINS))
    maes, edge_maes = [], []
    model.eval()
    for domain in DOMAINS:
        rows = groups[domain]
        if not rows:
            raise RuntimeError(f"Validation domain has no subjects: {domain}")
        indices = rng.permutation(len(rows))[:per_domain]
        for idx in indices:
            target, visible, mask, guide, coords, _ = batch_example(
                rng, device, coarse, stage2, bank_dir, groups, rows[int(idx)], augment=False
            )
            noise = torch.randn(target.shape, generator=torch.Generator(device=device).manual_seed(seed + int(idx)), device=device)
            state = torch.where(mask.bool(), noise, visible)
            clean = state
            for step in range(16):
                t = state.new_full((1,), step / 20)
                with torch.autocast("cuda", dtype=torch.float16):
                    clean = model(torch.cat([state, visible, mask, coords, guide], 1), t * 1000).float()
                if step == 15:
                    break
                velocity = (clean - state) / max(1 - step / 20, 0.05)
                state = torch.where(mask.bool(), state + 0.05 * velocity, visible)
            pred = torch.where(mask.bool(), clean.clamp(-1, 1), visible)
            maes.append(float(masked_mean((pred - target).abs(), mask)))
            grad_error, grad_count = 0.0, 0
            for axis in (2, 3, 4):
                m0 = mask.narrow(axis, 0, mask.shape[axis]-1)
                m1 = mask.narrow(axis, 1, mask.shape[axis]-1)
                edge_mask = torch.maximum(m0, m1)
                if edge_mask.sum() > 0:
                    grad_error += float(masked_mean((pred.diff(dim=axis) - target.diff(dim=axis)).abs(), edge_mask))
                    grad_count += 1
            edge_maes.append(grad_error / max(1, grad_count))
    return {"mask_mae": float(np.mean(maes)), "edge_mae": float(np.mean(edge_maes)), "subjects": len(maes)}


def atomic_checkpoint(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def train(steps, seed, run_dir, bank_root, coarse_ckpt, stage2_ckpt, base_ckpt,
          resume, validate_every, val_examples, init_ckpt=None):
    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_dir, train_groups = load_groups(bank_root, "train")
    val_dir, val_groups = load_groups(bank_root, "val")
    coarse_saved = torch.load(coarse_ckpt, map_location="cpu", weights_only=True)
    coarse = build_coarse().to(device).eval().requires_grad_(False)
    coarse.load_state_dict(coarse_saved["state"])
    stage_saved = torch.load(stage2_ckpt, map_location="cpu", weights_only=True)
    stage2 = make_prior(stage_saved["model_config"]).to(device).eval().requires_grad_(False)
    stage2.load_state_dict(stage_saved["model"])
    if init_ckpt is not None:
        initial_saved = torch.load(init_ckpt, map_location="cpu", weights_only=True)
        model_config = dict(initial_saved["model_config"])
        if model_config.get("in_channels") != 7:
            raise ValueError("--init-checkpoint must be a hierarchical 7-channel stage3 checkpoint")
        model = make_prior(model_config).to(device).train()
        model.load_state_dict(initial_saved["model"])
    else:
        base_saved = torch.load(base_ckpt, map_location="cpu", weights_only=True)
        model_config = dict(base_saved["model_config"], in_channels=7)
        model = make_prior(model_config).to(device).train()
        old = dict(base_saved["model"])
        key = "conv_in.conv.weight"
        old[key] = torch.cat([old[key], torch.zeros_like(old[key][:, :1])], dim=1)
        model.load_state_dict(old)
    ema = make_prior(model_config).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=5e-6)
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
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for step in range(first_step, steps + 1):
        target, visible, mask, guide, coords, _ = batch_example(
            rng, device, coarse, stage2, train_dir, train_groups, augment=True
        )
        t = torch.rand(1, device=device) * 0.90 + 0.03
        noise = torch.randn_like(target)
        time_b = t[:, None, None, None, None]
        state = torch.where(mask.bool(), (1 - time_b) * noise + time_b * target, visible)
        with torch.autocast("cuda", dtype=torch.float16):
            clean = model(torch.cat([state, visible, mask, coords, guide], 1), t * 1000)
        clean = clean.float()
        velocity = (clean - state) / (1 - time_b).clamp_min(0.05)
        loss = masked_mean((velocity - target + noise).square(), mask)
        loss = loss + 0.10 * masked_mean((clean - target).abs(), mask)
        grad_loss = target.new_zeros(())
        for axis in (2, 3, 4):
            td, cd = target.diff(dim=axis), clean.diff(dim=axis)
            m0 = mask.narrow(axis, 0, mask.shape[axis] - 1)
            m1 = mask.narrow(axis, 1, mask.shape[axis] - 1)
            grad_loss += masked_mean((td - cd).abs(), torch.maximum(m0, m1))
        loss += 0.05 * grad_loss / 3
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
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
        if step == first_step or step % 50 == 0 or step == steps:
            print(f"step={step}/{steps} loss={float(loss.detach()):.5f} elapsed={time.time()-start:.1f}s peak_gb={torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
        if step % validate_every == 0 or step == steps:
            metrics = validate(ema, coarse, stage2, val_dir, val_groups, val_examples, device, 77000)
            history.append({"step": step, **metrics})
            if metrics["mask_mae"] < best:
                best = metrics["mask_mae"]
                atomic_checkpoint(run_dir / "best.pt", {
                    "step": step, "model": ema.state_dict(), "model_config": model_config,
                    "base_checkpoint": str(init_ckpt or base_ckpt), "coarse_checkpoint": str(coarse_ckpt),
                    "stage2_checkpoint": str(stage2_ckpt), "validation": metrics,
                    "rf": "3d_hierarchical_guided_1mm_v1"})
            payload = {"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                       "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                       "scheduler": scheduler.state_dict(), "numpy_rng": rng.bit_generator.state,
                       "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                       "best": best, "history": history, "model_config": model_config,
                       "base_checkpoint": str(init_ckpt or base_ckpt), "coarse_checkpoint": str(coarse_ckpt),
                       "stage2_checkpoint": str(stage2_ckpt), "validation": metrics,
                       "rf": "3d_hierarchical_guided_1mm_v1"}
            atomic_checkpoint(run_dir / "latest.pt", payload)
            (run_dir / "validation.json").write_text(json.dumps(history, indent=2))
            print("validation", json.dumps(history[-1]), "best", best, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--coarse-checkpoint", type=Path, default=DEFAULT_COARSE)
    parser.add_argument("--stage2-checkpoint", type=Path, default=DEFAULT_STAGE2)
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_CKPT)
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Initialize directly from an existing 7-channel hierarchical stage3 checkpoint")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--val-examples", type=int, default=16)
    args = parser.parse_args()
    train(args.steps, args.seed, args.run_dir, args.bank_root, args.coarse_checkpoint,
          args.stage2_checkpoint, args.base_checkpoint, args.resume,
          args.validate_every, args.val_examples, args.init_checkpoint)
