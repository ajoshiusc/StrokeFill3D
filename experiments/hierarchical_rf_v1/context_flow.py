"""Wide-context 4 mm conditional rectified-flow anatomy prior."""

from __future__ import annotations

import torch

from strokefill3d.model import RectifiedFlowUNet


def build_model():
    return RectifiedFlowUNet(
        channels=(8, 16, 24, 32),
        attention_levels=(False, False, True, True),
        num_head_channels=(0, 0, 8, 8),
        num_res_blocks=1,
        anatomy_channels=3,
        use_flash_attention=False,
        activation_checkpointing=False,
        spatial_dims=3,
    )


def coords_from_origin(origin, shape, spacing=4.0, device=None):
    axes = [torch.arange(n, device=device, dtype=torch.float32) * spacing + float(o)
            for n, o in zip(shape, origin)]
    grid = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(grid, dim=0) / 100.0


def predict_velocity(model, state, visible, mask, coords, time):
    return model(state, visible, mask, time * 1000.0, coords)


@torch.inference_mode()
def sample(model, visible, hidden, target_mask, coords, seed=909, steps=32, readout=0.95):
    """Integrate a conditional flow only in the hidden coarse voxels."""
    device = visible.device
    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(visible.shape, generator=gen, device=device)
    state = torch.where(target_mask, noise, visible).clone()
    times = torch.linspace(0, readout, steps + 1, device=device)
    for t, t_next in zip(times[:-1], times[1:]):
        time = t.expand(len(state))
        v = predict_velocity(model, state, visible, hidden, coords, time)
        state = torch.where(target_mask, state + (t_next - t) * v, visible)
    time = times[-1].expand(len(state))
    v = predict_velocity(model, state, visible, hidden, coords, time)
    clean = state + (1 - readout) * v
    return torch.where(target_mask, clean, visible).clamp(-1, 1)
