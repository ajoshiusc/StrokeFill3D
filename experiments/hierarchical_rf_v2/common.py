"""Shared data, sampling and checkpoint helpers for the whole-brain (v2) cascade.

Every stage samples one mask slot of one subject, picks one connected
component as the generation target, and builds the 192 mm context exactly as
``strokefill3d.hierarchical_rf.infer`` does for that component.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, label

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next(p for p in HERE.parents if (p / "src" / "strokefill3d").is_dir())
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from strokefill3d.hierarchical_rf.guide import ROI_SIZE, extract, roi_start  # noqa: E402

SHAPE = (197, 233, 189)
MNI_ORIGIN = np.array([-98.0, -134.0, -72.0], dtype=np.float32)
PATCH = 96
MASK_CLASSES = (
    "cortical",
    "deep_grey",
    "periventricular",
    "territorial",
    "posterior_fossa",
    "midline_deep",
    "bilateral",
)
DEFAULT_DOMAINS = "atlas,arc,epibios,episurg,brats,ixi,sald,abide1,lemon,ucla_cnp"
DEFAULT_HEALTHY = "ixi,sald,abide1,lemon,ucla_cnp"
# Architectures of the published cascade, fixed here so a run from random
# initialization needs no earlier checkpoint. The 4 mm model is built by
# strokefill3d.hierarchical_rf.coarse.build_model.
STAGE2_CONFIG = {
    "spatial_dims": 3, "in_channels": 7, "out_channels": 1, "channels": [8, 16, 24, 32],
    "num_res_blocks": 1, "attention_levels": [False, False, True, True],
    "num_head_channels": [0, 0, 8, 8], "norm_num_groups": 8,
    "use_flash_attention": True, "activation_checkpointing": True,
}
STAGE3_CONFIG = {
    "spatial_dims": 3, "in_channels": 7, "out_channels": 1, "channels": [16, 32, 48, 64],
    "num_res_blocks": 1, "attention_levels": [False, False, True, True],
    "num_head_channels": [0, 0, 16, 16], "norm_num_groups": 8,
    "use_flash_attention": True, "activation_checkpointing": True,
}
TAGS = {
    "coarse": "conditional_linear_path_4mm_v2",
    "stage2": "3d_hierarchical_2mm_v2",
    "stage3": "3d_hierarchical_guided_1mm_v2",
}


def env_list(name, default):
    return tuple(x for x in os.environ.get(name, default).split(",") if x)


# --------------------------------------------------------------------------- bank


class Bank:
    """A v2 bank split: label volumes here, T1 volumes in the source bank."""

    def __init__(self, root, split, domains):
        self.directory = Path(root) / split
        rows = json.loads((self.directory / "manifest.json").read_text())
        self.rows = [r for r in rows if r["domain"] in domains]
        self.groups = {d: [r for r in self.rows if r["domain"] == d] for d in domains}
        self.groups = {d: rows for d, rows in self.groups.items() if rows}
        if not self.groups:
            raise RuntimeError(f"No subjects for domains {domains} in {self.directory}")

    def load(self, row):
        image = np.load(row["image_file"], mmap_mode="r")[0]
        labels = np.load(self.directory / row["file"], mmap_mode="r")
        return image, labels

    def sample_row(self, rng, healthy_domains=(), healthy_mass=0.0):
        domains = tuple(self.groups)
        if healthy_mass:
            healthy = tuple(d for d in domains if d in healthy_domains)
            mixed = tuple(d for d in domains if d not in healthy_domains)
            if healthy and mixed:
                domains = healthy if rng.random() < healthy_mass else mixed
        domain = domains[int(rng.integers(len(domains)))]
        rows = self.groups[domain]
        return rows[int(rng.integers(len(rows)))]


def validation_plan(bank, per_class, seed):
    """Fixed (row, slot) pairs: ``per_class`` per mask class, spread over domains."""
    rng = np.random.default_rng(seed)
    plan = []
    for mask_class in MASK_CLASSES:
        candidates = [(row, slot) for row in bank.rows for slot in row["slots"]
                      if slot["class"] == mask_class]
        if not candidates:
            continue
        by_domain = {}
        for row, slot in candidates:
            by_domain.setdefault(row["domain"], []).append((row, slot))
        domains = sorted(by_domain)
        rng.shuffle(domains)
        for i in range(per_class):
            pool = by_domain[domains[i % len(domains)]]
            plan.append(pool[int(rng.integers(len(pool)))])
    return plan


# --------------------------------------------------------------------- intensity


def augment_uint8(volume, rng, *, acquisition=True):
    """Bias field, gamma and histogram warp; optional mild blur and noise.

    Identical in spirit to the recipe of the published 1 mm fine stage. The
    same augmented volume supplies the visible input and the target.
    """
    x = volume.astype(np.float32) / 255.0
    grid = rng.normal(0.0, 0.035, size=(1, 1, 5, 6, 5)).astype(np.float32)
    bias = F.interpolate(torch.from_numpy(grid), size=x.shape, mode="trilinear",
                         align_corners=False)[0, 0].numpy()
    y = x * np.exp(np.clip(bias, -0.12, 0.12))
    gain, shift = rng.uniform(0.90, 1.10), rng.uniform(-0.025, 0.025)
    y = np.clip(y, 0, 1) ** rng.uniform(0.85, 1.18)
    xp = np.linspace(0, 1, 7)
    fp = np.r_[0.0, np.cumsum(rng.uniform(0.82, 1.18, size=6))]
    y = np.interp(y, xp, fp / fp[-1]).astype(np.float32)
    y = np.clip(gain * y + shift, 0, 1)
    if acquisition:
        if rng.random() < 0.25:
            sigma = [0.0, 0.0, 0.0]
            sigma[int(rng.integers(3))] = rng.uniform(0.35, 0.65)
            support = (x > 0).astype(np.float32)
            y = gaussian_filter(y * support, sigma) / gaussian_filter(support, sigma).clip(0.05)
        if rng.random() < 0.3:
            y = y + rng.normal(0.0, rng.uniform(0.003, 0.01), y.shape).astype(np.float32)
        y = np.clip(y, 0, 1)
    y[x == 0] = 0
    return np.rint(y * 255).astype(np.uint8)


# ----------------------------------------------------------------------- example


@dataclass
class Context:
    """One generation target in its 192 mm context, as inference would see it.

    With a tile, ``tile_*`` hold the 96 mm window of the 1 mm stage taken from
    the whole volume (padding outside it) and ``tile_start`` its volume start.
    """

    image: np.ndarray       # (192,)*3 float32 in [-1, 1]; -1 outside the brain
    hidden: np.ndarray      # (192,)*3 bool; slot, injury and padding
    target: np.ndarray      # (192,)*3 bool; the component to generate
    start: np.ndarray       # ROI start in volume voxels
    origin: np.ndarray      # ROI origin in MNI mm
    mask_class: str
    subject: str
    domain: str
    tile_start: np.ndarray | None = None
    tile_image: np.ndarray | None = None
    tile_hidden: np.ndarray | None = None
    tile_target: np.ndarray | None = None


def pick_component(slot_mask, rng):
    """One connected component, weighted by the square root of its size."""
    labels, count = label(slot_mask)
    if count == 1:
        return slot_mask
    sizes = np.bincount(labels.ravel())[1:].astype(np.float64)
    weights = np.sqrt(sizes) / np.sqrt(sizes).sum()
    choice = int(rng.choice(count, p=weights)) + 1
    return labels == choice


def make_context(bank, row, slot, rng, *, augment, acquisition=True, tile=None):
    """Build the context; ``tile`` is None, ``"random"`` (training) or ``"centred"``."""
    image_u8, labels = bank.load(row)
    slot_mask = (labels & (1 << slot["bit"])) != 0
    injury = (labels & 1) != 0
    target = pick_component(slot_mask, rng)
    points = np.argwhere(target)
    lo, hi = points.min(0), points.max(0) + 1
    if np.any(hi - lo > ROI_SIZE):
        raise RuntimeError(f"{row['subject']}: component wider than the 192 mm context")
    start = roi_start(lo, hi)
    image_u8 = np.asarray(image_u8)
    if augment:
        # Augment the whole volume so tiles outside the ROI stay consistent.
        image_u8 = augment_uint8(image_u8, rng, acquisition=acquisition)
    full_image = image_u8.astype(np.float32) / 127.5 - 1.0
    full_hidden = slot_mask | injury
    ctx = Context(
        image=extract(full_image, start, ROI_SIZE, -1.0),
        hidden=extract(full_hidden, start, ROI_SIZE, True),
        target=extract(target, start, ROI_SIZE, False),
        start=start,
        origin=MNI_ORIGIN + start.astype(np.float32),
        mask_class=slot["class"],
        subject=row["subject"],
        domain=row["domain"],
    )
    if tile is not None:
        tile_start = random_tile_start(target, rng) if tile == "random" else centred_tile_start(target)
        ctx.tile_start = tile_start
        ctx.tile_image = extract(full_image, tile_start, PATCH, -1.0)
        ctx.tile_hidden = extract(full_hidden, tile_start, PATCH, True)
        ctx.tile_target = extract(target, tile_start, PATCH, False)
    return ctx


def sample_example(bank, rng, *, healthy_domains, healthy_mass, augment=True, acquisition=True,
                   class_weights=None, tile=None):
    row = bank.sample_row(rng, healthy_domains, healthy_mass)
    slots = row["slots"]
    if class_weights:
        w = np.array([class_weights.get(s["class"], 1.0) for s in slots], dtype=np.float64)
        slot = slots[int(rng.choice(len(slots), p=w / w.sum()))]
    else:
        slot = slots[int(rng.integers(len(slots)))]
    return make_context(bank, row, slot, rng, augment=augment, acquisition=acquisition, tile=tile)


class ContextStream(torch.utils.data.IterableDataset):
    """Endless training contexts generated in DataLoader worker processes.

    Each worker seeds its own generator from (seed, start step, worker id), so
    a resumed run draws fresh examples rather than replaying earlier ones.
    """

    def __init__(self, bank_root, domains, healthy_domains, healthy_mass, *, seed, start_step,
                 acquisition=True, tile=None):
        super().__init__()
        self.args = (bank_root, domains)
        self.healthy_domains, self.healthy_mass = healthy_domains, healthy_mass
        self.seed, self.start_step = seed, start_step
        self.acquisition, self.tile = acquisition, tile

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, self.start_step, worker])
        bank = Bank(self.args[0], "train", self.args[1])
        while True:
            yield sample_example(bank, rng, healthy_domains=self.healthy_domains,
                                 healthy_mass=self.healthy_mass, acquisition=self.acquisition,
                                 tile=self.tile)


def _identity(item):
    return item


def context_loader(args, start_step, tile=None):
    stream = ContextStream(args.bank_root, split_list(args.domains), split_list(args.healthy_domains),
                           args.healthy_mass, seed=args.seed, start_step=start_step,
                           acquisition=not args.no_acquisition_augment, tile=tile)
    workers = max(0, int(args.workers))
    loader = torch.utils.data.DataLoader(
        stream, batch_size=None, num_workers=workers, collate_fn=_identity,
        prefetch_factor=4 if workers else None, persistent_workers=bool(workers),
    )
    return iter(loader)


def to_tensor(array, device, dtype=torch.float32):
    return torch.from_numpy(np.ascontiguousarray(array)).to(device=device, dtype=dtype)[None, None]


def random_tile_start(target, rng, jitter=36):
    """A 96 mm tile around a random target voxel, keeping a 12 voxel margin."""
    points = np.argwhere(target)
    voxel = points[int(rng.integers(len(points)))]
    return voxel - PATCH // 2 + rng.integers(-jitter, jitter + 1, 3)


def centred_tile_start(target):
    points = np.argwhere(target)
    return np.rint(points.mean(0)).astype(int) - PATCH // 2


# ------------------------------------------------------------------- metrics


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def edge_error(pred, target, mask):
    total = pred.new_zeros(())
    for axis in (2, 3, 4):
        m = torch.maximum(mask.narrow(axis, 0, mask.shape[axis] - 1),
                          mask.narrow(axis, 1, mask.shape[axis] - 1))
        total = total + masked_mean((pred.diff(dim=axis) - target.diff(dim=axis)).abs(), m)
    return total / 3


def summarize(records, key):
    """Macro means over mask classes and over domains, plus per-group detail."""
    by_class, by_domain = {}, {}
    for r in records:
        by_class.setdefault(r["class"], []).append(r[key])
        by_domain.setdefault(r["domain"], []).append(r[key])
    per_class = {k: float(np.mean(v)) for k, v in sorted(by_class.items())}
    per_domain = {k: float(np.mean(v)) for k, v in sorted(by_domain.items())}
    return {
        f"{key}_class_macro": float(np.mean(list(per_class.values()))),
        f"{key}_domain_macro": float(np.mean(list(per_domain.values()))),
        f"{key}_per_class": per_class,
        f"{key}_per_domain": per_domain,
        "examples": len(records),
    }


# ---------------------------------------------------------------- optimization


def warmup_cosine(optimizer, steps, warmup, final_ratio):
    """Linear warmup to the base rate, then cosine decay to ``final_ratio`` of it."""
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, steps - warmup))
        return final_ratio + (1 - final_ratio) * 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def ema_decay(step, target=0.999, horizon=2000):
    """EMA that tracks quickly early in a from-scratch run, then settles at ``target``."""
    return min(target, 1.0 - 1.0 / (1.0 + step / 10.0)) if step < horizon else target


def update_ema(ema, model, step):
    decay = ema_decay(step)
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1.0 - decay)


# ---------------------------------------------------------------- checkpoints


def atomic_save(path, payload):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def rng_state(rng, device):
    return {
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def restore_rng(saved, rng, device):
    rng.bit_generator.state = saved["numpy_rng"]
    torch.set_rng_state(saved["torch_rng"])
    if device.type == "cuda" and saved.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])


def add_common_args(parser):
    parser.add_argument("--bank-root", type=Path, required=True, help="v2 bank from remask_bank.py")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--val-per-class", type=int, default=6,
                        help="Fixed validation examples per mask class")
    parser.add_argument("--domains", default=os.environ.get("STROKEFILL_DOMAINS", DEFAULT_DOMAINS))
    parser.add_argument("--healthy-domains",
                        default=os.environ.get("STROKEFILL_HEALTHY_DOMAINS", DEFAULT_HEALTHY))
    parser.add_argument("--healthy-mass", type=float,
                        default=float(os.environ.get("STROKEFILL_HEALTHY_MASS", "0.55")),
                        help="Share of updates drawn from healthy domains (0 = uniform over domains)")
    parser.add_argument("--no-acquisition-augment", action="store_true")
    parser.add_argument("--warmup", type=int, default=1000, help="Linear learning-rate warmup steps")
    parser.add_argument("--init-checkpoint",
                        help="Optional warm start (default: random initialization)")
    parser.add_argument("--workers", type=int, default=8,
                        help="DataLoader processes that load, augment and crop examples")
    parser.add_argument("--device", default="cuda")
    return parser


def split_list(text):
    return tuple(x for x in text.split(",") if x)


def fork_devices(device):
    """Device list for ``torch.random.fork_rng`` so validation leaves training RNG intact."""
    return [torch.cuda.current_device()] if device.type == "cuda" else []


def history_writer(run_dir):
    run_dir = Path(run_dir)

    def write(history):
        (run_dir / "validation.json").write_text(json.dumps(history, indent=2))
    return write
