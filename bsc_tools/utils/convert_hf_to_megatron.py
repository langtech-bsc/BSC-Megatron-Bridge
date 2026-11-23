
#!/usr/bin/env python

"""
Convert a locally cached Hugging Face model into a native Megatron checkpoint.

The script:
1. Locates the Hugging Face model repository in the local cache.
2. Selects the most recently modified snapshot, or a specific snapshot
   when a commit SHA is provided through --revision.
3. Validates the selected snapshot and reads its model metadata.
4. Converts the model using Megatron-Bridge AutoBridge.
5. Generates a JSON report with model provenance and conversion metadata.

The script operates entirely offline and never downloads model files.

Required arguments:
- --hf-model-id
- --output-dir

Optional arguments:
- --revision: Exact Hugging Face commit SHA identifying a cached snapshot.
- --trust-remote-code: Allow execution of custom Hugging Face model code.
"""

import os

# Force Hugging Face libraries to operate offline.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import json
import platform
import re
import socket
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from rich.console import Console

from megatron.bridge import AutoBridge
from megatron.bridge.models.hf_pretrained.utils import is_safe_repo


console = Console()


def get_package_version(package_name: str) -> str | None:
    """Return the installed version of a Python package."""

    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def get_hf_cache_dir() -> Path:
    """Resolve the local Hugging Face Hub cache directory."""

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser().resolve()

    if os.environ.get("HF_CACHE"):
        return Path(os.environ["HF_CACHE"]).expanduser().resolve()

    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser().resolve()

    xdg_cache_home = Path(
        os.environ.get("XDG_CACHE_HOME", "~/.cache")
    ).expanduser()

    return (xdg_cache_home / "huggingface" / "hub").resolve()


def get_model_cache_dir(hf_model_id: str, cache_dir: Path) -> Path:
    """Return the local cache directory corresponding to a model repository."""

    repo_folder_name = f"models--{hf_model_id.replace('/', '--')}"

    return cache_dir / repo_folder_name


def get_snapshot_mtime(snapshot_path: Path) -> float:
    """Return the most recent local modification timestamp in a snapshot."""

    latest_mtime = snapshot_path.stat().st_mtime

    for root, dirs, files in os.walk(snapshot_path, followlinks=False):
        for name in dirs + files:
            entry_path = Path(root) / name
            entry_mtime = entry_path.lstat().st_mtime

            latest_mtime = max(latest_mtime, entry_mtime)

    return latest_mtime


def is_valid_model_snapshot(snapshot_path: Path) -> bool:
    """Check whether a snapshot contains configuration and model weights."""

    if not snapshot_path.is_dir():
        return False

    if not (snapshot_path / "config.json").is_file():
        return False

    has_safetensors = any(snapshot_path.glob("*.safetensors"))
    has_pytorch_weights = any(
        snapshot_path.glob("pytorch_model*.bin")
    )

    return has_safetensors or has_pytorch_weights


def resolve_model_snapshot(
    hf_model_id: str,
    cache_dir: Path,
    revision: str | None = None,
) -> tuple[Path, str]:
    """
    Resolve a local Hugging Face snapshot.

    If revision is provided, select the snapshot matching that commit SHA.
    Otherwise, select the most recently modified valid snapshot.
    """

    model_cache_dir = get_model_cache_dir(hf_model_id, cache_dir)
    snapshots_dir = model_cache_dir / "snapshots"

    if not snapshots_dir.is_dir():
        raise FileNotFoundError(
            f"No local Hugging Face cache found for model '{hf_model_id}'. "
            f"Expected directory: {snapshots_dir}. "
            "Download the model first using download_hf_model.py."
        )

    if revision is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError(
                f"Invalid Hugging Face commit SHA: {revision}"
            )

        commit_sha = revision.lower()
        snapshot_path = snapshots_dir / commit_sha

        if not snapshot_path.is_dir():
            raise FileNotFoundError(
                f"Snapshot '{commit_sha}' is not available in the local "
                f"cache for model '{hf_model_id}': {snapshot_path}"
            )

        return snapshot_path.resolve(), commit_sha

    # Find all locally cached snapshots identified by a commit SHA.
    snapshots = [
        snapshot
        for snapshot in snapshots_dir.iterdir()
        if snapshot.is_dir()
        and re.fullmatch(r"[0-9a-fA-F]{40}", snapshot.name)
        and is_valid_model_snapshot(snapshot)
    ]

    if not snapshots:
        raise FileNotFoundError(
            f"No valid local snapshots found for model '{hf_model_id}' "
            f"in: {snapshots_dir}. "
            "Download the model first using download_hf_model.py."
        )

    # Select the snapshot with the most recent local modification time.
    snapshot_path = max(snapshots, key=get_snapshot_mtime)
    commit_sha = snapshot_path.name.lower()

    return snapshot_path.resolve(), commit_sha


def get_model_metadata(model_path: Path) -> dict:
    """Read relevant model configuration metadata from a local snapshot."""

    config_path = model_path / "config.json"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Model configuration not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    relevant_fields = [
        "model_type",
        "architectures",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "max_position_embeddings",
        "torch_dtype",
        "tie_word_embeddings",
        "num_experts",
        "num_local_experts",
    ]

    return {
        key: config[key]
        for key in relevant_fields
        if key in config
    }


def validate_model_snapshot(model_path: Path) -> None:
    """Validate that the local snapshot contains model configuration and weights."""

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Local Hugging Face snapshot not found: {model_path}"
        )

    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing config.json in: {model_path}"
        )

    has_safetensors = any(model_path.glob("*.safetensors"))
    has_pytorch_weights = any(model_path.glob("pytorch_model*.bin"))

    if not has_safetensors and not has_pytorch_weights:
        raise FileNotFoundError(
            f"No model weight files found in: {model_path}"
        )


def main(
    hf_model_id: str,
    output_dir: str,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> None:
    """Convert a locally cached Hugging Face snapshot into a Megatron checkpoint."""

    # Locate the Hugging Face cache.
    cache_dir = get_hf_cache_dir()

    # Resolve the requested snapshot.
    model_path, commit_sha = resolve_model_snapshot(
        hf_model_id=hf_model_id,
        cache_dir=cache_dir,
        revision=revision,
    )

    # Validate the local model snapshot.
    validate_model_snapshot(model_path)

    output_path = (Path(output_dir) / commit_sha).resolve()

    # Prevent accidentally overwriting an existing checkpoint.
    if output_path.exists():
        if not output_path.is_dir() or any(output_path.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is not empty: {output_path}"
            )

    # Read model configuration from the local snapshot.
    model_metadata = get_model_metadata(model_path)

    # Determine whether remote code should be trusted.
    effective_trust_remote_code = is_safe_repo(
        trust_remote_code=trust_remote_code,
        hf_path=str(model_path),
    )

    console.print("\n[bold]Conversion configuration[/bold]")
    console.print(f"HF model: {hf_model_id}")
    console.print(f"HF cache directory: {cache_dir}")
    console.print(f"Local model path: {model_path}")
    console.print(f"Commit SHA: {commit_sha}")
    console.print(f"Output directory: {output_path}")
    console.print(
        f"Trust remote code: {effective_trust_remote_code}"
    )

    console.print("\n[bold]Model metadata[/bold]")
    console.print_json(json.dumps(model_metadata))

    # Convert local HF weights into a native Megatron checkpoint.
    console.print(
        "\n[bold]Converting Hugging Face model to Megatron...[/bold]"
    )

    AutoBridge.import_ckpt(
        str(model_path),
        str(output_path),
        torch_dtype="auto",
        trust_remote_code=effective_trust_remote_code,
    )

    console.print("[green]Megatron checkpoint created successfully.[/green]")

    # Build conversion report.
    report = {
        "conversion_status": "success",
        "conversion_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source_model": {
            "repo_id": hf_model_id,
            "commit_sha": commit_sha,
            "snapshot_path": str(model_path),
        },

        "model_metadata": model_metadata,

        "conversion": {
            "method": "AutoBridge.import_ckpt",
            "direction": "HuggingFace -> Megatron",
            "revision_used_for_conversion": commit_sha,
            "source": "local_huggingface_snapshot",
            "torch_dtype": "auto",
            "trust_remote_code": effective_trust_remote_code,
            "offline": True,
        },

        "output": {
            "format": "Megatron native checkpoint",
            "directory": str(output_path),
        },

        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "megatron_bridge_version": get_package_version(
                "megatron-bridge"
            ),
            "transformers_version": get_package_version(
                "transformers"
            ),
            "huggingface_hub_version": get_package_version(
                "huggingface-hub"
            ),
        },
    }

    # Save report inside the Megatron checkpoint directory.
    timestamp = datetime.now().strftime("%Y-%m-%d_%H_%M_%S")

    report_path = (output_path / f"conversion_report_{timestamp}.json").resolve()

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    console.print(f"\nConversion report: {report_path}")
    console.print("\n[bold green]Conversion completed![/bold green]")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Convert a locally cached Hugging Face model into a Megatron "
            "checkpoint. Automatically selects the most recently modified "
            "snapshot, or a specific cached snapshot when --revision is provided. "
            "No Internet connection is required."
        )
    )

    parser.add_argument(
        "--hf-model-id",
        type=str,
        required=True,
        help="Hugging Face model repository ID.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for the converted Megatron checkpoint.",
    )

    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help=(
            "Exact Hugging Face commit SHA of a locally cached snapshot. "
            "If omitted, the most recently modified valid snapshot is selected."
        ),
    )

    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow execution of custom Hugging Face model code.",
    )

    args = parser.parse_args()

    console.print(f"Arguments: {args}")

    main(
        hf_model_id=args.hf_model_id,
        output_dir=args.output_dir,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
