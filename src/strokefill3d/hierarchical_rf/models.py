"""Resolve the three hierarchical checkpoints locally or from the Hub."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_REPO_ID = "ajoshimlmodels/strokefill3d-hierarchical-rf-v1"
FILES = {
    "coarse": "coarse/best.pt",
    "stage2": "stage2/best.pt",
    "stage3": "stage3/best.pt",
}


def _complete(root: Path) -> dict[str, Path] | None:
    result = {name: root / rel for name, rel in FILES.items()}
    return result if all(path.is_file() for path in result.values()) else None


def resolve_checkpoints(model_dir=None, repo_id=None, revision="main", cache_dir=None):
    """Use complete local checkpoints; otherwise download the release bundle from HF.

    ``STROKEFILL3D_MODEL_DIR`` and ``STROKEFILL3D_MODEL_REPO`` can configure
    shared installations without changing a command line.
    """
    candidates = []
    if model_dir:
        candidates.append(Path(model_dir).expanduser())
    else:
        configured = os.environ.get("STROKEFILL3D_MODEL_DIR")
        if configured:
            candidates.append(Path(configured).expanduser())
        cache = Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        candidates.append(cache / "strokefill3d" / "models" / "hierarchical_rf_v1")
    for root in candidates:
        found = _complete(root)
        if found:
            return found
    if model_dir:
        raise FileNotFoundError(
            f"No complete hierarchical checkpoint bundle in {model_dir}; expected "
            "coarse/best.pt, stage2/best.pt and stage3/best.pt"
        )

    repo = repo_id or os.environ.get("STROKEFILL3D_MODEL_REPO") or DEFAULT_REPO_ID
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "The hierarchical checkpoints are not installed locally. Install the "
            "project with preprocessing support (`pip install -e '.[preprocess]'`) "
            "or pass --model-dir."
        ) from error
    downloaded = {}
    try:
        for name, filename in FILES.items():
            downloaded[name] = Path(
                hf_hub_download(
                    repo_id=repo,
                    filename=filename,
                    revision=revision,
                    cache_dir=cache_dir,
                )
            )
    except Exception as error:
        raise RuntimeError(
            f"Could not download the hierarchical model bundle from {repo}@{revision}. "
            "Check that the repository contains coarse/best.pt, stage2/best.pt, "
            "and stage3/best.pt and that your Hugging Face account has access. "
            "A local bundle can be supplied with --model-dir."
        ) from error
    return downloaded
