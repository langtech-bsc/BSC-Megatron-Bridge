
#!/usr/bin/env python

"""
Verify that a saved Megatron checkpoint preserves the original
Hugging Face model weights.

The verification procedure is:

1. Locate the original Hugging Face model in the local cache.
2. Select the most recently modified snapshot, or a specific snapshot
   when a commit SHA is provided through --revision.
3. Export the saved Megatron checkpoint back to Hugging Face format.
4. Compare all model tensors between the original and exported models.
5. Generate a JSON verification report.

The comparison is performed tensor by tensor using Safetensors.
Numerical error calculations are processed in smaller chunks to reduce
additional memory consumption.

The script operates entirely offline and never downloads model files.
"""

import os

# Force Hugging Face libraries to operate offline.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil

import torch
from rich.console import Console
from rich.table import Table
from safetensors import safe_open

from megatron.bridge import AutoBridge


console = Console()

# Maximum number of elements processed at once during numerical comparison.
COMPARISON_CHUNK_SIZE = 1_000_000


def get_hf_cache_dir() -> Path:
    """Resolve the local Hugging Face Hub cache directory."""

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser().resolve()

    if os.environ.get("HF_CACHE"):
        return Path(os.environ["HF_CACHE"]).expanduser().resolve()

    if os.environ.get("HF_HOME"):
        return (Path(os.environ["HF_HOME"]).expanduser()).resolve()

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

    return has_safetensors


def resolve_hf_model(
    hf_model_id: str,
    revision: str | None = None,
) -> tuple[Path, str]:
    """
    Resolve a Hugging Face model from the local cache.

    If revision is provided, select the snapshot matching that commit SHA.
    Otherwise, select the most recently modified valid snapshot.
    """

    cache_dir = get_hf_cache_dir()

    model_cache_dir = get_model_cache_dir(
        hf_model_id=hf_model_id,
        cache_dir=cache_dir,
    )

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

        if not is_valid_model_snapshot(snapshot_path):
            raise FileNotFoundError(
                f"Snapshot '{commit_sha}' does not contain a valid "
                f"Safetensors model: {snapshot_path}"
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
            f"No valid local Safetensors snapshots found for model "
            f"'{hf_model_id}' in: {snapshots_dir}. "
            "Download the model first using download_hf_model.py."
        )

    # Select the snapshot with the most recent local modification time.
    snapshot_path = max(snapshots, key=get_snapshot_mtime)
    commit_sha = snapshot_path.name.lower()

    return snapshot_path.resolve(), commit_sha


def get_safetensors_weight_map(model_dir: Path) -> dict[str, Path]:
    """
    Build a mapping between tensor names and their Safetensors files.

    Supports both single-file and sharded Hugging Face checkpoints.
    """

    index_path = model_dir / "model.safetensors.index.json"

    if index_path.exists():

        with open(index_path, "r", encoding="utf-8") as file:
            index = json.load(file)

        weight_map = {
            name: model_dir / filename
            for name, filename in index["weight_map"].items()
        }

        missing_files = sorted({
            str(path)
            for path in weight_map.values()
            if not path.is_file()
        })

        if missing_files:
            raise FileNotFoundError(
                f"Missing Safetensors shards: {missing_files}"
            )

        return weight_map

    safetensors_files = sorted(model_dir.glob("*.safetensors"))

    if not safetensors_files:
        raise FileNotFoundError(
            f"No Safetensors files found in {model_dir}. "
            "This verification script currently requires Safetensors weights."
        )

    weight_map = {}

    for shard_path in safetensors_files:

        with safe_open(shard_path, framework="pt", device="cpu") as shard:

            for tensor_name in shard.keys():

                if tensor_name in weight_map:
                    raise ValueError(
                        f"Duplicate tensor found: {tensor_name}"
                    )

                weight_map[tensor_name] = shard_path

    return weight_map


def compare_weights(
    reference_dir: Path,
    exported_dir: Path,
    atol: float,
    rtol: float,
) -> dict:
    """
    Compare the original HF weights against the exported HF weights.

    Only one pair of corresponding tensors is loaded at a time.
    Numerical error calculations are processed in smaller chunks.
    """

    console.print("\n[bold]Building tensor maps...[/bold]")

    reference_map = get_safetensors_weight_map(reference_dir)
    exported_map = get_safetensors_weight_map(exported_dir)

    reference_keys = set(reference_map)
    exported_keys = set(exported_map)

    missing_keys = sorted(reference_keys - exported_keys)
    unexpected_keys = sorted(exported_keys - reference_keys)

    common_keys = sorted(reference_keys & exported_keys)

    console.print(f"Reference tensors: {len(reference_keys)}")
    console.print(f"Exported tensors:  {len(exported_keys)}")
    console.print(f"Common tensors:    {len(common_keys)}")

    # Group tensors by their corresponding source and exported shards.
    shard_pairs = defaultdict(list)

    for tensor_name in common_keys:

        pair = (
            reference_map[tensor_name],
            exported_map[tensor_name],
        )

        shard_pairs[pair].append(tensor_name)

    shape_mismatches = []
    dtype_mismatches = []
    tensor_results = []

    mismatched_elements = 0
    total_elements = 0

    total_absolute_error = 0.0
    global_max_absolute_error = 0.0
    global_max_relative_error = 0.0

    console.print("\n[bold]Comparing tensors...[/bold]")

    for (reference_shard, exported_shard), tensor_names in shard_pairs.items():

        with safe_open(
            reference_shard,
            framework="pt",
            device="cpu",
        ) as reference_file:

            with safe_open(
                exported_shard,
                framework="pt",
                device="cpu",
            ) as exported_file:

                for tensor_name in tensor_names:

                    reference_tensor = reference_file.get_tensor(tensor_name)
                    exported_tensor = exported_file.get_tensor(tensor_name)

                    if reference_tensor.shape != exported_tensor.shape:

                        shape_mismatches.append({
                            "name": tensor_name,
                            "reference_shape": list(reference_tensor.shape),
                            "exported_shape": list(exported_tensor.shape),
                        })

                        continue

                    if reference_tensor.dtype != exported_tensor.dtype:

                        dtype_mismatches.append({
                            "name": tensor_name,
                            "reference_dtype": str(reference_tensor.dtype),
                            "exported_dtype": str(exported_tensor.dtype),
                        })

                    num_elements = reference_tensor.numel()

                    tensor_max_absolute_error = 0.0
                    tensor_max_relative_error = 0.0
                    tensor_total_absolute_error = 0.0
                    tensor_mismatched_elements = 0

                    # Process numerical comparisons in smaller chunks.
                    reference_flat = reference_tensor.reshape(-1)
                    exported_flat = exported_tensor.reshape(-1)

                    for start in range(
                        0,
                        num_elements,
                        COMPARISON_CHUNK_SIZE,
                    ):

                        end = min(
                            start + COMPARISON_CHUNK_SIZE,
                            num_elements,
                        )

                        reference_values = reference_flat[
                            start:end
                        ].to(torch.float64)

                        exported_values = exported_flat[
                            start:end
                        ].to(torch.float64)

                        absolute_error = torch.abs(
                            reference_values - exported_values
                        )

                        # Identical values, including matching infinities,
                        # have zero absolute error.
                        equal_values = reference_values == exported_values

                        absolute_error = torch.where(
                            equal_values,
                            torch.zeros_like(absolute_error),
                            absolute_error,
                        )

                        # Treat NaN and infinite differences explicitly.
                        absolute_error = torch.nan_to_num(
                            absolute_error,
                            nan=float("inf"),
                            posinf=float("inf"),
                        )

                        chunk_max_absolute_error = (
                            absolute_error.max().item()
                            if absolute_error.numel()
                            else 0.0
                        )

                        chunk_absolute_error_sum = (
                            absolute_error.sum().item()
                        )

                        denominator = torch.clamp(
                            torch.abs(reference_values),
                            min=torch.finfo(torch.float64).tiny,
                        )

                        relative_error = absolute_error / denominator

                        relative_error = torch.nan_to_num(
                            relative_error,
                            nan=float("inf"),
                            posinf=float("inf"),
                        )

                        chunk_max_relative_error = (
                            relative_error.max().item()
                            if relative_error.numel()
                            else 0.0
                        )

                        close = torch.isclose(
                            reference_values,
                            exported_values,
                            atol=atol,
                            rtol=rtol,
                            equal_nan=False,
                        )

                        chunk_mismatched_elements = (
                            (~close).sum().item()
                        )

                        tensor_max_absolute_error = max(
                            tensor_max_absolute_error,
                            chunk_max_absolute_error,
                        )

                        tensor_max_relative_error = max(
                            tensor_max_relative_error,
                            chunk_max_relative_error,
                        )

                        tensor_total_absolute_error += (
                            chunk_absolute_error_sum
                        )

                        tensor_mismatched_elements += (
                            chunk_mismatched_elements
                        )

                    tensor_mean_absolute_error = (
                        tensor_total_absolute_error / num_elements
                        if num_elements
                        else 0.0
                    )

                    mismatched_elements += tensor_mismatched_elements
                    total_elements += num_elements

                    total_absolute_error += tensor_total_absolute_error

                    global_max_absolute_error = max(
                        global_max_absolute_error,
                        tensor_max_absolute_error,
                    )

                    global_max_relative_error = max(
                        global_max_relative_error,
                        tensor_max_relative_error,
                    )

                    tensor_results.append({
                        "name": tensor_name,
                        "shape": list(reference_tensor.shape),
                        "reference_dtype": str(reference_tensor.dtype),
                        "exported_dtype": str(exported_tensor.dtype),
                        "max_absolute_error": tensor_max_absolute_error,
                        "mean_absolute_error": tensor_mean_absolute_error,
                        "max_relative_error": tensor_max_relative_error,
                        "mismatched_elements": tensor_mismatched_elements,
                        "total_elements": num_elements,
                    })

                    del reference_tensor
                    del exported_tensor
                    del reference_flat
                    del exported_flat

    mean_absolute_error = (
        total_absolute_error / total_elements
        if total_elements else 0.0
    )

    all_close = (
        len(missing_keys) == 0
        and len(unexpected_keys) == 0
        and len(shape_mismatches) == 0
        and mismatched_elements == 0
        and len(common_keys) > 0
    )

    # Display the tensors with the largest absolute differences.
    worst_tensors = sorted(
        tensor_results,
        key=lambda item: item["max_absolute_error"],
        reverse=True,
    )[:20]

    table = Table(title="Weight Verification Results")

    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row("Reference tensors", str(len(reference_keys)))
    table.add_row("Exported tensors", str(len(exported_keys)))
    table.add_row("Missing tensors", str(len(missing_keys)))
    table.add_row("Unexpected tensors", str(len(unexpected_keys)))
    table.add_row("Shape mismatches", str(len(shape_mismatches)))
    table.add_row("Dtype mismatches", str(len(dtype_mismatches)))
    table.add_row("Total elements", f"{total_elements:,}")
    table.add_row("Mismatched elements", f"{mismatched_elements:,}")
    table.add_row(
        "Maximum absolute error",
        f"{global_max_absolute_error:.10e}",
    )
    table.add_row(
        "Mean absolute error",
        f"{mean_absolute_error:.10e}",
    )
    table.add_row(
        "Maximum relative error",
        f"{global_max_relative_error:.10e}",
    )
    table.add_row("Absolute tolerance", str(atol))
    table.add_row("Relative tolerance", str(rtol))

    console.print(table)

    if worst_tensors:

        worst_table = Table(
            title="20 Tensors with Largest Absolute Differences"
        )

        worst_table.add_column("Tensor")
        worst_table.add_column("Max absolute error", justify="right")
        worst_table.add_column("Mismatched elements", justify="right")

        for result in worst_tensors:

            worst_table.add_row(
                result["name"],
                f"{result['max_absolute_error']:.6e}",
                str(result["mismatched_elements"]),
            )

        console.print(worst_table)

    return {
        "all_close": all_close,
        "reference_tensors": len(reference_keys),
        "exported_tensors": len(exported_keys),
        "common_tensors": len(common_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "total_elements": total_elements,
        "mismatched_elements": mismatched_elements,
        "max_absolute_error": global_max_absolute_error,
        "mean_absolute_error": mean_absolute_error,
        "max_relative_error": global_max_relative_error,
        "atol": atol,
        "rtol": rtol,
        "worst_tensors": worst_tensors,
    }


def main(args: argparse.Namespace) -> None:
    """Export a Megatron checkpoint and verify its weights against HF."""

    checkpoint_dir = Path(args.megatron_checkpoint).resolve()

    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(
            f"Megatron checkpoint not found: {checkpoint_dir}"
        )

    export_dir = (
        Path(args.hf_export_dir).resolve()
        if args.hf_export_dir 
        else Path(checkpoint_dir / f"tmp_hf_exported_model").resolve()  
    )

    if export_dir.exists():
        if not export_dir.is_dir() or any(export_dir.iterdir()):
            raise FileExistsError(
                f"HF export directory must be empty: {export_dir}"
            )

    export_dir.mkdir(parents=True, exist_ok=True)

    # Resolve the original Hugging Face model from the local cache.
    reference_dir, commit_sha = resolve_hf_model(
        hf_model_id=args.hf_model_id,
        revision=args.revision,
    )

    console.print("\n[bold]Verification configuration[/bold]")
    console.print(f"HF model:       {args.hf_model_id}")
    console.print(f"HF revision:    {commit_sha}")
    console.print(f"HF snapshot:    {reference_dir}")
    console.print(f"HF cache:       {get_hf_cache_dir()}")
    console.print(f"Megatron ckpt:  {checkpoint_dir}")
    console.print(f"HF export:      {export_dir}")

    # Create the bridge using the local HF snapshot.
    bridge = AutoBridge.from_hf_pretrained(
        str(reference_dir),
        trust_remote_code=args.trust_remote_code,
    )

    # Export the SAVED Megatron checkpoint back to HF format.
    console.print(
        "\n[bold]Exporting saved Megatron checkpoint to Hugging Face...[/bold]"
    )

    bridge.export_ckpt(
        megatron_path=str(checkpoint_dir),
        hf_path=str(export_dir),
        show_progress=True,
        strict=True,
    )

    console.print("[green]Megatron checkpoint export completed.[/green]")

    # Compare original and exported weights.
    results = compare_weights(
        reference_dir=reference_dir,
        exported_dir=export_dir,
        atol=args.atol,
        rtol=args.rtol,
    )

    report = {
        "verification_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "hf_model_id": args.hf_model_id,
        "revision": commit_sha,
        "reference_snapshot": str(reference_dir),
        "megatron_checkpoint": str(checkpoint_dir),
        "hf_export": str(export_dir),
        "verification": results,
        "environment": {
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
    }

    timestamp = datetime.now().strftime("%Y-%m-%d_%H_%M_%S")

    report_path = (
        Path(args.report_dir / f"verification_report_{timestamp}.json").resolve() 
        if args.report_dir 
        else Path(checkpoint_dir / f"verification_report_{timestamp}.json").resolve() 
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=True,
        )

    console.print(f"\nVerification report: {report_path}")

    # Remove the temporary Hugging Face export if verification passed.
    if not args.keep_hf_export and results["all_close"]:
        shutil.rmtree(export_dir)
        console.print(f"Removed temporary Hugging Face export: {export_dir}")
    elif args.keep_hf_export:
        console.print(f"Keeping Hugging Face export: {export_dir}")
    else:
        console.print(
            f"Keeping Hugging Face export because verification failed: {export_dir}"
        )

    if results["all_close"]:

        console.print(
            "\n[bold green]SUCCESS: All model weights match "
            "within the specified tolerances.[/bold green]"
        )

    else:

        console.print(
            "\n[bold red]FAILED: The original and exported "
            "model weights do not match.[/bold red]"
        )

        raise SystemExit(1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Verify a Megatron checkpoint against its original Hugging Face "
            "model using locally cached Safetensors weights. Automatically "
            "selects the most recently modified snapshot, or a specific "
            "cached snapshot when --revision is provided. "
            "No Internet connection is required."
        )
    )

    parser.add_argument(
        "--hf-model-id",
        type=str,
        required=True,
        help="Original Hugging Face model repository ID.",
    )

    parser.add_argument(
        "--megatron-checkpoint",
        type=str,
        required=True,
        help="Path to the saved Megatron checkpoint.",
    )

    parser.add_argument(
        "--hf-export-dir",
        type=str,
        required=False,
        default=None,
        help=(
            "Empty directory where the Megatron checkpoint will be exported."
            "Defaults to megatron-checkpoint/tmp_hf_exported_model directory."
        ),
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

    parser.add_argument(
        "--atol",
        type=float,
        default=1e-3,
        help="Absolute tolerance for numerical comparison.",
    )

    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-3,
        help="Relative tolerance for numerical comparison.",
    )

    parser.add_argument(
        "--report-dir",
        type=str,
        default=None,
        help=(
            "Optional directory for the JSON verification report. "
            "Defaults to megatron-checkpoint directory."
        ),
    )

    parser.add_argument(
        "--keep-hf-export",
        action="store_true",
        help="Keep the Hugging Face export directory after verification.",
    )

    args = parser.parse_args()

    console.print(f"Arguments: {args}")

    main(args)
