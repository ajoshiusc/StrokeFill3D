#!/usr/bin/env python3
"""Compare the starting and BraTS-fine-tuned stage3 models on reserved cases."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, default=Path.home() / "Projects/StrokeFill3D")
    p.add_argument("--bank-root", type=Path, required=True)
    p.add_argument("--initial-checkpoint", type=Path, required=True)
    p.add_argument("--fine-tuned-checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.project_root / "experiments/hierarchical_rf_v1"))
    sys.path.insert(0, str(a.project_root / "src"))
    from context_flow import build_model as build_coarse
    from train_stage3 import DOMAINS, load_groups, validate
    from strokefill3d.normal_prior.core import make_prior

    torch.set_num_threads(4)
    device = torch.device("cuda")
    bank = Path(a.bank_root)
    directory, groups = load_groups(bank, "final_holdout")
    n = sum(len(groups[d]) for d in DOMAINS)
    if n < 1 or any(not groups[d] for d in DOMAINS):
        raise RuntimeError("Reserved final holdout is empty or missing a domain")
    root = Path("/deneb_disk/strokefill-runs/hierarchical_rf_v1")
    coarse_saved = torch.load(root / "coarse/best.pt", map_location="cpu", weights_only=True)
    coarse = build_coarse().to(device).eval().requires_grad_(False)
    coarse.load_state_dict(coarse_saved["state"])
    stage_saved = torch.load(root / "stage2/best.pt", map_location="cpu", weights_only=True)
    stage2 = make_prior(stage_saved["model_config"]).to(device).eval().requires_grad_(False)
    stage2.load_state_dict(stage_saved["model"])

    results = {}
    for label, path in (("starting_stage3", a.initial_checkpoint),
                        ("brats_finetuned_stage3", a.fine_tuned_checkpoint)):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = make_prior(saved["model_config"]).to(device).eval().requires_grad_(False)
        model.load_state_dict(saved["model"])
        results[label] = validate(model, coarse, stage2, directory, groups,
                                  n, device, 8675309)
        print(label, json.dumps(results[label], sort_keys=True), flush=True)
        del model
    report = {"evaluation": "subject-disjoint synthetic healthy-region masks",
              "subjects": {d: [r["subject"] for r in groups[d]] for d in DOMAINS},
              "initial_checkpoint": str(a.initial_checkpoint),
              "fine_tuned_checkpoint": str(a.fine_tuned_checkpoint),
              "results": results}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    print("saved", a.output)


if __name__ == "__main__":
    main()
