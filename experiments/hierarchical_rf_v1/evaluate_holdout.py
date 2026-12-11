"""One-shot evaluation on the reserved, subject-disjoint final holdout bank."""

from __future__ import annotations

import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next((p for p in HERE.parents if (p / "src" / "strokefill3d").is_dir()),
                    HERE.parents[1])
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from context_flow import build_model as build_coarse, coords_from_origin, sample as sample_coarse
from strokefill3d.mixed_rf.core import sample
from strokefill3d.normal_prior.core import coordinate_maps, make_prior
from strokefill3d.normal_prior.external_infer import extract_patch, plan_tiles

ORIGIN = np.array([-98, -134, -72], dtype=np.float32)
CTX = 192
DOMAINS = ("atlas", "arc", "epibios", "episurg")
DATA_ROOT = Path(os.environ.get("STROKEFILL_DATA_ROOT", "data"))
DEFAULT_BANK = Path(os.environ.get("STROKEFILL_HIER_BANK", DATA_ROOT / "hierarchical_rf_v1_bank"))
DEFAULT_RUN = Path(os.environ.get("STROKEFILL_HIER_RUN", "runs/hierarchical_rf_v1"))
DEFAULT_BASE = Path(os.environ.get("STROKEFILL_BASE_CHECKPOINT", DATA_ROOT / "checkpoints" / "rf96_base.pt"))


def crop(array, start, fill):
    start = np.asarray(start, dtype=int)
    hi = np.minimum(start + CTX, array.shape)
    lo = np.maximum(start, 0)
    out = np.full((CTX,) * 3, fill, dtype=array.dtype)
    dst = tuple(slice(int(a-s), int(b-s)) for a, b, s in zip(lo, hi, start))
    src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    if np.all(hi > lo):
        out[dst] = array[src]
    return out


def masked_downsample(target, hidden, mask, scale):
    valid = 1 - hidden.float()
    visible = F.avg_pool3d(target * valid, scale, scale) / F.avg_pool3d(valid, scale, scale).clamp_min(.05)
    hidden_s = F.max_pool3d(hidden.float(), scale, scale) > 0
    mask_s = F.max_pool3d(mask.float(), scale, scale) > 0
    return torch.where(hidden_s, 0, visible), hidden_s, mask_s


@torch.inference_mode()
def stage2_guide(coarse, stage2, roi, hidden, mask, origin, seed):
    image = torch.from_numpy(roi)[None, None].cuda()
    h = torch.from_numpy(hidden.astype(np.float32))[None, None].cuda()
    m = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
    visible4, hidden4, mask4 = masked_downsample(image, h, m, 4)
    coords4 = coords_from_origin(origin, (48,) * 3, spacing=4, device="cuda")[None]
    guide4 = sample_coarse(coarse, visible4, hidden4, mask4, coords4,
                           seed=seed, steps=12, readout=.75)
    visible2, hidden2, mask2 = masked_downsample(image, h, m, 2)
    guide2 = visible2.clone()
    guide2[..., 24:72, 24:72, 24:72] = F.interpolate(
        guide4[..., 12:36, 12:36, 12:36], size=(48,) * 3,
        mode="trilinear", align_corners=False)
    coords2 = coordinate_maps(torch.as_tensor(origin, dtype=torch.float32, device="cuda")[None], (96,) * 3, 2)
    state = torch.where(mask2, torch.randn_like(visible2), visible2)
    for step in range(16):
        time = step / 20
        t = state.new_full((1,), time)
        with torch.autocast("cuda", dtype=torch.float16):
            clean = stage2(torch.cat([state, visible2, mask2.float(), coords2, guide2], 1), t * 1000).float()
        if step == 15:
            break
        velocity = (clean - state) / max(1 - time, .05)
        state = torch.where(mask2, state + .05 * velocity, visible2)
    pred2 = torch.where(mask2, clean.clamp(-1, 1), visible2)
    return F.interpolate(pred2, size=(192,) * 3, mode="trilinear", align_corners=False)[0, 0].cpu().numpy()


def scores(pred, target, mask):
    mae = float(np.mean(np.abs(pred[mask] - target[mask])))
    edge_errors = []
    for axis in range(3):
        pdelta = np.diff(pred, axis=axis)
        tdelta = np.diff(target, axis=axis)
        a = np.take(mask, range(mask.shape[axis]-1), axis=axis)
        b = np.take(mask, range(1, mask.shape[axis]), axis=axis)
        pair = a | b
        if pair.any():
            edge_errors.append(float(np.mean(np.abs(pdelta[pair] - tdelta[pair]))))
    return {"mask_mae": mae, "cortical_edge_mae": float(np.mean(edge_errors))}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    device = torch.device("cuda")
    bank_root, run_root = Path(args.bank_root), Path(args.run_dir)
    rows = json.loads((bank_root / "final_holdout" / "manifest.json").read_text())
    by_domain = {d: [r for r in rows if r["domain"] == d] for d in DOMAINS}
    coarse_saved = torch.load(run_root / "coarse" / "best.pt", map_location="cpu", weights_only=True)
    coarse = build_coarse().to(device).eval()
    coarse.load_state_dict(coarse_saved["state"])
    stage2_saved = torch.load(run_root / "stage2" / "best.pt", map_location="cpu", weights_only=True)
    stage2 = make_prior(stage2_saved["model_config"]).to(device).eval()
    stage2.load_state_dict(stage2_saved["model"])
    stage3_saved = torch.load(run_root / "stage3" / "best.pt", map_location="cpu", weights_only=True)
    stage3 = make_prior(stage3_saved["model_config"]).to(device).eval()
    stage3.load_state_dict(stage3_saved["model"])
    base_saved = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
    base = make_prior(base_saved["model_config"]).to(device).eval()
    base.load_state_dict(base_saved["model"])
    report = {}
    for domain in DOMAINS:
        if not by_domain[domain]:
            raise RuntimeError(f"No final holdout subjects for domain {domain}")
        for case_idx, row in enumerate(by_domain[domain]):
            packed = np.load(bank_root / "final_holdout" / row["file"], mmap_mode="r")
            raw, labels = packed[0], packed[1]
            mask = (labels & (2 << (case_idx % 3))) != 0
            hidden = mask | ((labels & 1) != 0)
            target = raw.astype(np.float32) / 127.5 - 1
            points = np.argwhere(mask)
            center = np.rint((points.min(0) + points.max(0)) / 2).astype(int)
            roi_start = center - CTX // 2
            roi = crop(target, roi_start, -1).astype(np.float32)
            roi_mask = crop(mask, roi_start, False)
            roi_hidden = crop(hidden, roi_start, True)
            guide_roi = stage2_guide(coarse, stage2, roi, roi_hidden, roi_mask,
                                     ORIGIN + roi_start, 51000 + case_idx)
            guide_volume = np.where(hidden, 0.0, target).astype(np.float32)
            lo, hi = np.maximum(roi_start, 0), np.minimum(roi_start + CTX, target.shape)
            src = tuple(slice(int(a-s), int(b-s)) for a, b, s in zip(lo, hi, roi_start))
            dst = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            region = guide_volume[dst]
            support = mask[dst]
            region[support] = guide_roi[src][support]
            guide_volume[dst] = region

            baseline, guided = target.copy(), target.copy()
            for tile_idx, (start, owned) in enumerate(plan_tiles(mask)):
                local_mask = extract_patch(mask, start, fill=False)
                local_hidden = extract_patch(hidden, start, fill=False)
                local_image = np.where(local_hidden, 0, extract_patch(target, start, fill=-1)).astype(np.float32)
                local_guide = extract_patch(guide_volume, start, fill=-1).astype(np.float32)
                origin = torch.as_tensor(ORIGIN + start, dtype=torch.float32, device=device)[None]
                image_t = torch.from_numpy(local_image[None, None]).to(device)
                mask_t = torch.from_numpy(local_mask[None, None].astype(np.float32)).to(device)
                guide_t = torch.from_numpy(local_guide[None, None]).to(device)
                seed = 91000 + case_idx * 31 + tile_idx
                pred_base = sample(base, image_t, mask_t, origin, seed=seed, endpoint_step=15)[0, 0].cpu().numpy()
                pred_guided = sample(stage3, image_t, mask_t, origin, seed=seed,
                                     tissue_priors=guide_t, endpoint_step=15)[0, 0].cpu().numpy()
                local = owned - start
                idx = tuple(local.T)
                gidx = tuple(owned.T)
                baseline[gidx] = pred_base[idx]
                guided[gidx] = pred_guided[idx]
            if not np.array_equal(baseline[~mask], target[~mask]) or not np.array_equal(guided[~mask], target[~mask]):
                raise RuntimeError("Inference changed visible target voxels")
            key = row["subject"]
            report[key] = {"domain": domain, "mask_voxels": int(mask.sum()),
                           "rf96": scores(baseline, target, mask),
                           "hierarchical": scores(guided, target, mask)}
            print(key, json.dumps(report[key], sort_keys=True), flush=True)
    means = {}
    for domain in DOMAINS:
        cases = [v for v in report.values() if v["domain"] == domain]
        means[domain] = {name: {metric: float(np.mean([c[name][metric] for c in cases]))
                                for metric in ("mask_mae", "cortical_edge_mae")}
                         for name in ("rf96", "hierarchical")}
    output = run_root / "final_holdout_evaluation.json"
    output.write_text(json.dumps({"cases": report, "domain_means": means}, indent=2))
    print("FINAL_HOLDOUT", output)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--base-checkpoint", type=Path, default=DEFAULT_BASE)
    run(parser.parse_args())
