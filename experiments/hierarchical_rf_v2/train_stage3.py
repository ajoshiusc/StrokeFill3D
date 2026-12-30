"""Train the 1 mm guided RF stage on whole-brain masks.

The 4 mm and 2 mm checkpoints are frozen. Each update draws a 96 mm tile
around a random voxel of the target component, so the deep interior of large
masks is trained as often as their edges. The guide comes from
``strokefill3d.hierarchical_rf.guide`` (v2 policy), exactly as at inference.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    MNI_ORIGIN,
    PATCH,
    STAGE3_CONFIG,
    TAGS,
    Bank,
    add_common_args,
    atomic_save,
    context_loader,
    edge_error,
    fork_devices,
    history_writer,
    make_context,
    masked_mean,
    restore_rng,
    rng_state,
    split_list,
    summarize,
    to_tensor,
    update_ema,
    validation_plan,
    warmup_cosine,
)
from train_stage2 import load_coarse
from strokefill3d.hierarchical_rf.guide import make_guide_tensor
from strokefill3d.mixed_rf.core import sample as sample_fine
from strokefill3d.normal_prior.core import coordinate_maps, make_prior


def load_stage2(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("rf") != TAGS["stage2"]:
        raise ValueError(f"{path} is not a v2 (whole-brain) 2 mm checkpoint")
    model = make_prior(saved["model_config"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved["model"])
    return model


def tile_from_roi(volume, offset):
    """Crop a 96 mm tile at ``offset`` (ROI voxels) from a (1, 1, 192^3) tensor, zero-padded."""
    size = volume.shape[-1]
    lo = np.maximum(offset, 0)
    hi = np.minimum(offset + PATCH, size)
    out = volume.new_zeros((1, 1, PATCH, PATCH, PATCH))
    if np.all(hi > lo):
        dst = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, offset))
        src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        out[(..., *dst)] = volume[(..., *src)]
    return out


def stage3_batch(ctx, coarse, stage2, device, seed, guide_options):
    """Tile inputs as inference builds them: visible image, mask, coordinates and guide."""
    with torch.inference_mode():
        guide_roi = make_guide_tensor(
            coarse, stage2, to_tensor(ctx.image, device), to_tensor(ctx.hidden, device),
            to_tensor(ctx.target, device), ctx.origin, seed, full_guide=True, **guide_options)
        pred_tile = tile_from_roi(guide_roi, ctx.tile_start - ctx.start)
        target = to_tensor(ctx.tile_image, device)
        hidden = to_tensor(ctx.tile_hidden, device).bool()
        mask = to_tensor(ctx.tile_target, device)
        visible = torch.where(hidden, 0.0, target)
        # Inference fills the guide volume with the 2 mm prediction inside the
        # component and with the visible image (0 where hidden) elsewhere.
        guide = torch.where(mask.bool(), pred_tile, visible)
        origin = torch.as_tensor(MNI_ORIGIN + ctx.tile_start, dtype=torch.float32, device=device)[None]
        coords = coordinate_maps(origin, (PATCH,) * 3, 1)
    return tuple(x.clone() for x in (target, visible, mask, coords, guide))


def objective(model, target, visible, mask, coords, guide, t, noise):
    tb = t[:, None, None, None, None]
    state = torch.where(mask.bool(), (1 - tb) * noise + tb * target, visible)
    with torch.autocast("cuda", dtype=torch.float16, enabled=target.is_cuda):
        clean = model(torch.cat([state, visible, mask, coords, guide], 1), t * 1000)
    clean = clean.float()
    velocity = (clean - state) / (1 - tb).clamp_min(0.05)
    loss = masked_mean((velocity - target + noise).square(), mask)
    loss = loss + 0.10 * masked_mean((clean - target).abs(), mask)
    return loss + 0.05 * edge_error(clean, target, mask)


@torch.inference_mode()
def validate(model, coarse, stage2, bank, plan, device, seed, guide_options):
    """Sampled 1 mm fills of a centred tile, scored per mask class and domain."""
    model.eval()
    rng = np.random.default_rng(seed)
    records = []
    for i, (row, slot) in enumerate(plan):
        ctx = make_context(bank, row, slot, rng, augment=False, tile="centred")
        target, visible, mask, coords, guide = stage3_batch(
            ctx, coarse, stage2, device, seed + i, guide_options)
        if not mask.any():
            continue
        origin = torch.as_tensor(MNI_ORIGIN + ctx.tile_start, dtype=torch.float32, device=device)[None]
        noise = torch.randn(visible.shape, generator=torch.Generator().manual_seed(seed + i)).to(device)
        pred = sample_fine(model, visible, mask, origin, steps=20, tissue_priors=guide,
                           endpoint_step=15, initial_noise=noise)
        records.append({"class": ctx.mask_class, "domain": ctx.domain,
                        "mae": float(masked_mean((pred - target).abs(), mask)),
                        "edge": float(edge_error(pred, target, mask))})
    return {**summarize(records, "mae"), **summarize(records, "edge")}


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--coarse-checkpoint", required=True, help="v2 coarse/best.pt")
    p.add_argument("--stage2-checkpoint", required=True, help="v2 stage2/best.pt")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--coarse-readout", type=float, default=0.75)
    p.add_argument("--stage2-endpoint-step", type=int, default=15)
    a = p.parse_args()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    guide_options = {"coarse_readout": a.coarse_readout, "stage2_endpoint_step": a.stage2_endpoint_step}
    val = Bank(a.bank_root, "val", split_list(a.domains))
    plan = validation_plan(val, a.val_per_class, a.seed + 1)
    coarse = load_coarse(a.coarse_checkpoint, device)
    stage2 = load_stage2(a.stage2_checkpoint, device)

    model = make_prior(STAGE3_CONFIG).to(device).train()
    if a.init_checkpoint:
        model.load_state_dict(torch.load(a.init_checkpoint, map_location="cpu", weights_only=True)["model"])
    ema = make_prior(STAGE3_CONFIG).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = warmup_cosine(opt, a.steps, a.warmup, 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=512)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    write_history = history_writer(a.run_dir)
    first, best, history = 1, math.inf, []
    if a.resume:
        saved = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"]); ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        sched.load_state_dict(saved["scheduler"]); restore_rng(saved, rng, device)
        first, best, history = int(saved["step"]) + 1, float(saved["best"]), saved["history"]
        print(f"resuming at step {first}", flush=True)

    examples = context_loader(a, first, tile="random")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for step in range(first, a.steps + 1):
        batch = [stage3_batch(next(examples), coarse, stage2, device, int(rng.integers(2**31)),
                              guide_options) for _ in range(a.batch_size)]
        target, visible, mask, coords, guide = (torch.cat(x) for x in zip(*batch))
        t = torch.rand(len(target), device=device) * 0.90 + 0.03
        noise = torch.randn_like(target)
        loss = objective(model, target, visible, mask, coords, guide, t, noise)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            sched.step()
            update_ema(ema, model, step)
        if step % 50 == 0 or step == first or step == a.steps:
            peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(f"step={step}/{a.steps} loss={float(loss.detach()):.5f} lr={sched.get_last_lr()[0]:.2e} "
                  f"elapsed_min={(time.time() - start) / 60:.1f} peak_gb={peak:.2f}", flush=True)
        if step % a.validate_every == 0 or step == a.steps:
            with torch.random.fork_rng(devices=fork_devices(device)):
                metrics = validate(ema, coarse, stage2, val, plan, device, a.seed + 2, guide_options)
            model.train()
            history.append({"step": step, **metrics})
            write_history(history)
            score = metrics["mae_class_macro"]
            print("validation", json.dumps(history[-1]), flush=True)
            if score < best:
                best = score
                atomic_save(a.run_dir / "best.pt", {
                    "step": step, "model": ema.state_dict(), "model_config": STAGE3_CONFIG,
                    "coarse_checkpoint": str(a.coarse_checkpoint),
                    "stage2_checkpoint": str(a.stage2_checkpoint), "validation": metrics,
                    "rf": TAGS["stage3"], "bank": str(a.bank_root)})
            atomic_save(a.run_dir / "latest.pt", {
                "step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                "scheduler": sched.state_dict(), **rng_state(rng, device), "best": best,
                "history": history, "model_config": STAGE3_CONFIG, "rf": TAGS["stage3"]})


if __name__ == "__main__":
    main()
