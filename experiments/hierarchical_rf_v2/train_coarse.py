"""Train (or warm-start) the 4 mm conditional RF stage on whole-brain masks."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    TAGS,
    Bank,
    add_common_args,
    atomic_save,
    fork_devices,
    history_writer,
    context_loader,
    make_context,
    restore_rng,
    rng_state,
    split_list,
    update_ema,
    warmup_cosine,
    summarize,
    to_tensor,
    validation_plan,
)
from strokefill3d.hierarchical_rf.coarse import build_model, coords_from_origin
from strokefill3d.hierarchical_rf.guide import masked_pool

SCALE = 4


def coarse_batch(ctx, device):
    image = to_tensor(ctx.image, device)
    hidden = to_tensor(ctx.hidden, device)
    target_mask = to_tensor(ctx.target, device)
    target = F.avg_pool3d(image, SCALE, SCALE)
    visible, hidden4 = masked_pool(image, hidden, SCALE)
    mask4 = F.max_pool3d(target_mask, SCALE, SCALE) > 0
    coords = coords_from_origin(ctx.origin, (48,) * 3, SCALE, device)[None]
    return target, visible, hidden4, mask4, coords


def objective(model, target, visible, hidden, mask, coords, time_t, noise):
    """Rectified-flow loss with clean-image and tissue-boundary terms (as v1)."""
    t = time_t[:, None, None, None, None]
    state = torch.where(mask, (1 - t) * noise + t * target, visible)
    with torch.autocast("cuda", dtype=torch.float16, enabled=target.is_cuda):
        v = model(state, visible, hidden.float(), time_t * 1000.0, coords)
    v = v.float()
    n = mask.sum().clamp_min(1)
    flow = ((v - (target - noise)).square() * mask).sum() / n
    clean = state + (1 - t) * v
    clean_l1 = ((clean - target).abs() * mask).sum() / n
    edge = target.new_zeros(())
    for axis in (-1, -2, -3):
        pair = mask.narrow(axis, 0, mask.size(axis) - 1) | mask.narrow(axis, 1, mask.size(axis) - 1)
        gt = target.diff(dim=axis)
        weight = pair.float() * (0.2 + gt.abs().clamp(max=1.0))
        edge = edge + ((clean.diff(dim=axis) - gt).abs() * weight).sum() / weight.sum().clamp_min(1)
    return flow + 0.12 * clean_l1 + 0.08 * edge, clean


@torch.inference_mode()
def validate(model, bank, plan, device, seed):
    model.eval()
    rng = np.random.default_rng(seed)
    stream = torch.Generator(device=device).manual_seed(seed)
    records = []
    for row, slot in plan:
        ctx = make_context(bank, row, slot, rng, augment=False)
        target, visible, hidden, mask, coords = coarse_batch(ctx, device)
        noise = torch.randn(target.shape, generator=stream, device=device)
        for t in (0.25, 0.5, 0.75):
            loss, clean = objective(model, target, visible, hidden, mask, coords,
                                    torch.full((1,), t, device=device), noise)
            mae = float(((clean - target).abs() * mask).sum() / mask.sum().clamp_min(1))
            records.append({"class": ctx.mask_class, "domain": ctx.domain,
                            "objective": float(loss), "mae": mae})
    return {**summarize(records, "objective"), **summarize(records, "mae")}


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2)
    a = p.parse_args()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    domains = split_list(a.domains)
    val = Bank(a.bank_root, "val", domains)
    plan = validation_plan(val, a.val_per_class, a.seed + 1)

    model = build_model().to(device).train()
    if a.init_checkpoint:
        saved = torch.load(a.init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved.get("state", saved.get("ema")))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = warmup_cosine(opt, a.steps, a.warmup, 0.2)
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
    elif a.init_checkpoint:
        initial = validate(ema, val, plan, device, a.seed + 2)
        (a.run_dir / "initial_validation.json").write_text(json.dumps(initial, indent=2))
        print("initial validation", json.dumps(initial), flush=True)

    examples = context_loader(a, first)
    start, roll = time.time(), []
    for step in range(first, a.steps + 1):
        batch = [coarse_batch(next(examples), device) for _ in range(a.batch_size)]
        target, visible, hidden, mask, coords = (torch.cat(x) for x in zip(*batch))
        gen = torch.Generator(device=device).manual_seed(a.seed + step)
        noise = torch.randn(target.shape, generator=gen, device=device)
        time_t = 0.01 + 0.94 * torch.rand(len(target), generator=gen, device=device)
        loss, _ = objective(model, target, visible, hidden, mask, coords, time_t, noise)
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
        roll.append(float(loss.detach()))
        if step % 50 == 0 or step == a.steps:
            print(f"step={step}/{a.steps} loss={np.mean(roll):.5f} "
                  f"elapsed_min={(time.time() - start) / 60:.1f}", flush=True)
            roll.clear()
        if step % a.validate_every == 0 or step == a.steps:
            with torch.random.fork_rng(devices=fork_devices(device)):
                metrics = validate(ema, val, plan, device, a.seed + 2)
            model.train()
            history.append({"step": step, **metrics})
            write_history(history)
            score = metrics["objective_class_macro"]
            print("validation", json.dumps(history[-1]), flush=True)
            if score < best:
                best = score
                atomic_save(a.run_dir / "best.pt", {
                    "step": step, "state": ema.state_dict(), "ema": ema.state_dict(),
                    "validation": metrics, "rf": TAGS["coarse"],
                    "init_checkpoint": a.init_checkpoint, "bank": str(a.bank_root)})
            atomic_save(a.run_dir / "latest.pt", {
                "step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                "scheduler": sched.state_dict(), **rng_state(rng, device),
                "best": best, "history": history, "rf": TAGS["coarse"]})


if __name__ == "__main__":
    main()
