"""End-to-end T1 MRI lesion inpainting with the hierarchical RF model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from strokefill3d.normal_prior.assets import ASSETS, sha256
from strokefill3d.normal_prior.medical import sitk_module
from strokefill3d.normal_prior.preprocess import prepare

from .infer import inpaint_prepared


def _matches_prepared(args, prepared):
    record = prepared / "preprocessing.json"
    if not record.is_file():
        return False
    saved = json.loads(record.read_text())
    inputs = saved.get("input_files", {})
    expected = {str(Path(args.image).resolve()): sha256(args.image),
                str(Path(args.lesion_mask).resolve()): sha256(args.lesion_mask)}
    if args.brain_mask:
        expected[str(Path(args.brain_mask).resolve())] = sha256(args.brain_mask)
    if args.template:
        expected[str(Path(args.template).resolve())] = sha256(args.template)
        expected[str(Path(args.template_mask).resolve())] = sha256(args.template_mask)
    # A reviewed brain mask must be named again to reuse its preparation.
    provided = saved.get("brain_extraction", {}).get("method") == "provided_mask"
    if provided != bool(args.brain_mask):
        return False
    remaining = {path: digest for path, digest in inputs.items() if path not in expected}
    if not args.template:
        # Without --template the preparation used the checksum-pinned cached pair.
        pinned = {ASSETS["template"][2], ASSETS["template_mask"][2]}
        if sorted(remaining.values()) != sorted(pinned):
            return False
    elif remaining:
        return False
    return (
        all(inputs.get(path) == digest for path, digest in expected.items())
        and sorted(saved.get("lesion_labels") or []) == sorted(args.labels)
    )


def _prepare(args, prepared):
    if (prepared / "preprocessing.json").is_file():
        if _matches_prepared(args, prepared):
            print(f"Reusing matching preparation: {prepared}", flush=True)
            return
        raise ValueError(
            f"{prepared} already contains a different or older preparation. "
            "Choose a new --prepared-dir or remove that directory after checking it."
        )
    sitk = sitk_module()
    old_threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    try:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
        prepare(SimpleNamespace(
            image=args.image,
            lesion_labels=args.lesion_mask,
            labels=args.labels,
            output_dir=str(prepared),
            template=args.template,
            template_mask=args.template_mask,
            cache_dir=args.cache_dir,
            brain_mask=args.brain_mask,
            synthstrip_weights=args.synthstrip_weights,
            brain_device=args.brain_device,
            threads=args.threads,
            registration="affine",
        ))
        record = prepared / "preprocessing.json"
        metadata = json.loads(record.read_text())
        metadata["lesion_labels"] = args.labels
        record.write_text(json.dumps(metadata, indent=2))
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(old_threads)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a T1 and aligned lesion mask, then run hierarchical 3D rectified-flow inpainting."
    )
    parser.add_argument("--image", required=True, help="Input T1-weighted 3D NIfTI")
    parser.add_argument("--lesion-mask", "--mask", dest="lesion_mask", required=True,
                        help="Aligned binary or labeled lesion NIfTI")
    parser.add_argument("--output", required=True, help="Inpainted T1 NIfTI in MNI template space")
    parser.add_argument("--labels", nargs="+", type=int, default=[1],
                        help="Mask label values to fill (default: 1)")
    parser.add_argument("--brain-mask", help="Optional reviewed binary mask on the input T1 grid")
    parser.add_argument("--prepared-dir", help="Keep/reuse preprocessing outputs (defaults beside output)")
    parser.add_argument("--template", help="Exact model MNI template; cached default if omitted")
    parser.add_argument("--template-mask", help="Matching template brain mask")
    parser.add_argument("--synthstrip-weights", help="Local SynthStrip weights for offline use")
    parser.add_argument("--cache-dir", help="Cache location for preprocessing and model files")
    parser.add_argument("--model-dir", help="Local model bundle containing coarse/, stage2/ and stage3/")
    parser.add_argument("--model-repo", help="Hugging Face model repo (default can be set with STROKEFILL3D_MODEL_REPO)")
    parser.add_argument("--revision", default="main", help="Hugging Face branch, tag, or commit (default: main, the latest published weights)")
    parser.add_argument("--device", default="cuda", help="Inference device, for example cuda or cpu")
    parser.add_argument("--brain-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dilation", type=int, default=2,
                        help="Unconditional binary mask dilation in voxels (default: 2)")
    parser.add_argument(
        "--contralateral", choices=["whole", "component", "off"], default="component",
        help="Opposite-hemisphere guidance: 'component' (default) for each one-sided component "
             "whose mirror is intact; 'whole' only when the entire large fill is one-sided "
             "(earlier behaviour); 'off'",
    )
    parser.add_argument(
        "--no-contralateral-guidance", action="store_true",
        help="Same as --contralateral off",
    )
    parser.add_argument("--coarse-readout", type=float, default=0.75,
                        help="4 mm flow time at which the clean estimate is read (default 0.75)")
    parser.add_argument("--stage2-endpoint-step", type=int, default=15,
                        help="2 mm Euler step (of 20) at which the clean estimate is read (default 15)")
    parser.add_argument("--stage3-endpoint-step", type=int, default=15,
                        help="1 mm Euler step (of 20) at which the clean estimate is read; "
                             "20 integrates to t=1 (default 15)")
    parser.add_argument("--save-guide", action="store_true",
                        help="Also write the 2 mm guide, upsampled to 1 mm, as OUTPUT.guide.nii.gz")
    parser.add_argument("--seed", type=int, default=909)
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU threads for preprocessing and inference (default: 4)")
    args = parser.parse_args()
    if args.dilation < 0 or args.threads < 1:
        parser.error("--dilation must be nonnegative and --threads positive")
    if not 0 < args.coarse_readout < 1:
        parser.error("--coarse-readout must be between 0 and 1")
    if not 0 <= args.stage2_endpoint_step <= 19:
        parser.error("--stage2-endpoint-step must be in 0..19")
    if not 10 <= args.stage3_endpoint_step <= 20:
        parser.error("--stage3-endpoint-step must be in 10..20")
    if bool(args.template) != bool(args.template_mask):
        parser.error("Supply both --template and --template-mask, or neither")

    output = Path(args.output).expanduser().resolve()
    prepared = Path(args.prepared_dir).expanduser().resolve() if args.prepared_dir else output.with_name(output.name + ".prepared")
    _prepare(args, prepared)
    inpaint_prepared(
        prepared,
        output,
        model_dir=args.model_dir,
        model_repo=args.model_repo,
        revision=args.revision,
        cache_dir=args.cache_dir,
        device=args.device,
        dilation=args.dilation,
        seed=args.seed,
        contralateral_guidance=not args.no_contralateral_guidance,
        contralateral_mode="off" if args.no_contralateral_guidance else args.contralateral,
        coarse_readout=args.coarse_readout,
        stage2_endpoint_step=args.stage2_endpoint_step,
        stage3_endpoint_step=args.stage3_endpoint_step,
        save_guide=args.save_guide,
        threads=args.threads,
    )
    print(f"Inpainted MNI-space T1: {output}", flush=True)
    print(f"Preparation/QC files: {prepared}", flush=True)


if __name__ == "__main__":
    main()
