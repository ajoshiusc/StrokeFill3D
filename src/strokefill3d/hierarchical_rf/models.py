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
    """Use an explicit local bundle or resolve one release snapshot from the Hub.

    ``STROKEFILL3D_MODEL_DIR`` and ``STROKEFILL3D_MODEL_REPO`` can configure
    shared installations without changing a command line.
    """
    local_dir = model_dir or os.environ.get("STROKEFILL3D_MODEL_DIR")
    if local_dir:
        found = _complete(Path(local_dir).expanduser())
        if found:
            return found
        if model_dir:
            raise FileNotFoundError(
                f"No complete hierarchical checkpoint bundle in {local_dir}; expected "
                "coarse/best.pt, stage2/best.pt and stage3/best.pt"
            )

    repo = repo_id or os.environ.get("STROKEFILL3D_MODEL_REPO") or DEFAULT_REPO_ID
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "Install StrokeFill3D with its dependencies to download checkpoints, "
            "or supply a local bundle with --model-dir."
        ) from error

    try:
        # Resolve the branch once so all three stages come from the same revision.
        snapshot = Path(
            snapshot_download(
                repo_id=repo,
                revision=revision,
                cache_dir=cache_dir,
                allow_patterns=list(FILES.values()),
            )
        )
        found = _complete(snapshot)
        if found is None:
            missing = [
                filename for filename in FILES.values()
                if not (snapshot / filename).is_file()
            ]
            raise FileNotFoundError(f"Missing checkpoints in {snapshot}: {', '.join(missing)}")
    except Exception as error:
        raise RuntimeError(
            f"Could not load the hierarchical model bundle from {repo}@{revision}. "
            f"{error} "
            "A complete local bundle can be supplied with --model-dir."
        ) from error
    return found
