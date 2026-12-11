"""Train a 4 mm conditional RF prior on large held-out-safe lesion masks."""

from __future__ import annotations

import os

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next((p for p in HERE.parents if (p / "src" / "strokefill3d").is_dir()),
                    HERE.parents[1])
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from context_flow import build_model, coords_from_origin, predict_velocity
from intensity_augment import augment_uint8

DATA_ROOT = Path(os.environ.get("STROKEFILL_DATA_ROOT", "data"))
RUN_ROOT = Path(os.environ.get("STROKEFILL_HIER_RUN", "runs/hierarchical_rf_v1"))
DEFAULT_BANK = Path(os.environ.get("STROKEFILL_HIER_BANK", DATA_ROOT / "hierarchical_rf_v1_bank"))
DEFAULT_RUN = RUN_ROOT / "coarse"
ORIGIN = np.array([-98, -134, -72], dtype=np.float32)
SCALE = 4
CTX = 192
DS = CTX // SCALE


class MaskBank:
    def __init__(self, root, split):
        self.directory = Path(root) / split
        self.rows = json.loads((self.directory / "manifest.json").read_text())
        self.groups = {}
        for domain in ("atlas", "arc", "epibios", "episurg"):
            rows = [row for row in self.rows if row["domain"] == domain]
            self.groups[domain] = rows

    def get(self, rng):
        domain = rng.choice(tuple(self.groups))
        row = self.groups[domain][rng.integers(len(self.groups[domain]))]
        data = np.load(self.directory / row["file"], mmap_mode="r")
        slot = int(rng.integers(len(row["counts"])))
        return data[0], data[1], 1 << (slot + 1), row["subject"]


def extract(array, center, fill=0):
    lo = np.asarray(center, dtype=int) - CTX // 2
    hi = lo + CTX
    src_lo = np.maximum(lo, 0)
    src_hi = np.minimum(hi, array.shape)
    dst_lo = src_lo - lo
    dst_hi = dst_lo + (src_hi - src_lo)
    out = np.full((CTX,) * 3, fill, dtype=array.dtype)
    out[tuple(slice(a, b) for a, b in zip(dst_lo, dst_hi))] = array[
        tuple(slice(a, b) for a, b in zip(src_lo, src_hi))
    ]
    return out, lo


def make_example(bank, rng, device, augment):
    raw, labels, bit, subject = bank.get(rng)
    target_full = (labels & bit) != 0
    hidden_full = target_full | ((labels & 1) != 0)
    coords = np.argwhere(target_full)
    center = coords[rng.integers(len(coords))]
    # A 192 mm context contains the whole 96 mm synthetic cortical mask.
    image, lo = extract(raw, center, 0)
    target_mask, _ = extract(target_full.astype(np.uint8), center, 0)
    hidden, _ = extract(hidden_full.astype(np.uint8), center, 0)
    target_mask = target_mask.astype(bool)
    hidden = hidden.astype(bool)
    if augment:
        image = augment_uint8(image, rng)
    y = image.astype(np.float32) / 127.5 - 1
    # Pool only observed intensities, so a partly hidden 4 mm voxel cannot
    # leak target values through average pooling.
    valid = ~hidden
    yt = torch.from_numpy(y)[None, None].to(device)
    mt = torch.from_numpy(hidden.astype(np.float32))[None, None].to(device)
    tt = torch.from_numpy(target_mask.astype(np.float32))[None, None].to(device)
    vt = torch.from_numpy(valid.astype(np.float32))[None, None].to(device)
    target = F.avg_pool3d(yt, SCALE, SCALE)
    hidden_coarse = F.max_pool3d(mt, SCALE, SCALE) > 0
    target_coarse = F.max_pool3d(tt, SCALE, SCALE) > 0
    visible = F.avg_pool3d(yt * vt, SCALE, SCALE) / F.avg_pool3d(vt, SCALE, SCALE).clamp_min(.05)
    visible = torch.where(hidden_coarse, 0, visible)
    roi_origin = ORIGIN + lo.astype(np.float32)
    coordinates = coords_from_origin(roi_origin, (DS,) * 3, SCALE, device)[None]
    return target, visible, hidden_coarse, target_coarse, coordinates, subject


def rf_objective(model, target, visible, hidden, target_mask, coords, time, noise):
    t = time[:, None, None, None, None]
    state = torch.where(target_mask, (1 - t) * noise + t * target, visible)
    v_target = target - noise
    with torch.autocast("cuda", dtype=torch.float16, enabled=target.is_cuda):
        v = predict_velocity(model, state, visible, hidden, coords, time)
    flow_loss = ((v - v_target).square() * target_mask).sum() / target_mask.sum().clamp_min(1)
    clean = state + (1 - t) * v
    clean_loss = ((clean - target).abs() * target_mask).sum() / target_mask.sum().clamp_min(1)
    # Low-resolution boundary emphasis keeps tissue transitions from being
    # optimized as only average intensity. It stays within masked support.
    edge_loss = target.new_zeros(())
    for axis in (-1, -2, -3):
        pair = target_mask.narrow(axis, 0, target_mask.size(axis) - 1) | target_mask.narrow(
            axis, 1, target_mask.size(axis) - 1
        )
        gt_edge = target.diff(dim=axis)
        pred_edge = clean.diff(dim=axis)
        weight = pair.float() * (0.2 + gt_edge.abs().clamp(max=1.0))
        edge_loss += ((pred_edge - gt_edge).abs() * weight).sum() / weight.sum().clamp_min(1)
    return flow_loss + 0.12 * clean_loss + 0.08 * edge_loss, clean


@torch.inference_mode()
def validate(model, bank, size, device, seed):
    rng = np.random.default_rng(seed)
    stream = torch.Generator(device=device).manual_seed(seed + 1)
    losses, maes = [], []
    model.eval()
    for _ in range(size):
        target, visible, hidden, target_mask, coords, _ = make_example(bank, rng, device, False)
        noise = torch.randn(target.shape, generator=stream, device=device)
        time_t = torch.rand(1, generator=stream, device=device) * .90 + .05
        loss, clean = rf_objective(model, target, visible, hidden, target_mask, coords, time_t, noise)
        losses.append(float(loss))
        maes.append(float(((clean - target).abs() * target_mask).sum() / target_mask.sum().clamp_min(1)))
    return {"objective": float(np.mean(losses)), "masked_mae": float(np.mean(maes))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--validate-every", type=int, default=300)
    p.add_argument("--checkpoint-every", type=int, default=300)
    p.add_argument("--val-examples", type=int, default=32)
    p.add_argument("--bank-root", type=Path, default=DEFAULT_BANK)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(374091)
    rng = np.random.default_rng(374091)
    device = torch.device(a.device)
    train, val = MaskBank(a.bank_root, "train"), MaskBank(a.bank_root, "val")
    model = build_model().to(device).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=4e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=512)
    out = a.run_dir
    out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    history = []
    start = time.time()
    roll = []
    first_step = 1
    if a.resume:
        saved = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        scheduler.load_state_dict(saved["scheduler"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        first_step = int(saved["step"]) + 1
        best = float(saved.get("best", best))
        history = saved.get("history", [])
        print(f"resuming at step {first_step}", flush=True)
    for step in range(first_step, a.steps + 1):
        batch = [make_example(train, rng, device, True) for _ in range(a.batch_size)]
        target = torch.cat([x[0] for x in batch])
        visible = torch.cat([x[1] for x in batch])
        hidden = torch.cat([x[2] for x in batch])
        target_mask = torch.cat([x[3] for x in batch])
        coords = torch.cat([x[4] for x in batch])
        gen = torch.Generator(device=device).manual_seed(374091 + step)
        noise = torch.randn(target.shape, generator=gen, device=device)
        time_t = .01 + .94 * torch.rand(a.batch_size, generator=gen, device=device)
        opt.zero_grad(set_to_none=True)
        loss, _ = rf_objective(model, target, visible, hidden, target_mask, coords, time_t, noise)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .01)
        roll.append(float(loss.detach()))
        if step % 50 == 0 or step == a.steps:
            print(f"step={step} loss={np.mean(roll):.5f} elapsed_min={(time.time()-start)/60:.1f}", flush=True)
            roll.clear()
        if step % a.validate_every == 0 or step == a.steps:
            metrics = validate(ema, val, a.val_examples, device, 14900)
            row = {"step": step, **metrics}
            history.append(row)
            (out / "validation.json").write_text(json.dumps(history, indent=2))
            print("validation", json.dumps(row), flush=True)
            improved = metrics["objective"] < best
            if improved:
                best = metrics["objective"]
            checkpoint = {"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                          "state": ema.state_dict(),
                          "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                          "scheduler": scheduler.state_dict(), "numpy_rng": rng.bit_generator.state,
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                          "best": best, "history": history, "validation": metrics,
                          "rf": "conditional_linear_path_4mm_v1"}
            temp = out / "latest.tmp"
            torch.save(checkpoint, temp)
            temp.replace(out / "latest.pt")
            if improved:
                temp = out / "best.tmp"
                torch.save(checkpoint, temp)
                temp.replace(out / "best.pt")
        elif step % a.checkpoint_every == 0:
            checkpoint = {"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                          "state": ema.state_dict(),
                          "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                          "scheduler": scheduler.state_dict(), "numpy_rng": rng.bit_generator.state,
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                          "best": best, "history": history, "rf": "conditional_linear_path_4mm_v1"}
            temp = out / "latest.tmp"
            torch.save(checkpoint, temp)
            temp.replace(out / "latest.pt")


if __name__ == "__main__":
    main()
