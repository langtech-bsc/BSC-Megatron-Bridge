
#!/usr/bin/env python

"""
Download a Hugging Face model into the local Hugging Face cache.

The script:
1. Resolves the requested model (defaults to the last revision, optionally an specific revision) to an immutable commit SHA.
2. Downloads the complete model repository at that exact revision.
3. Retrieves model configuration metadata.
4. Generates a JSON report with download provenance.
"""

import argparse
import json
import platform
import socket
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from rich.console import Console


console = Console()


def get_package_version(package_name: str) -> str | None:
    """Return the installed version of a Python package."""

    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def resolve_hf_revision(
    hf_model_id: str,
    revision: str | None,
) -> dict:
    """Resolve a Hugging Face revision to an immutable commit SHA."""

    console.print(
        f"Resolving Hugging Face revision: {revision or 'default branch'}"
    )

    model_info = HfApi().model_info(
        repo_id=hf_model_id,
        revision=revision,
    )

    if not model_info.sha:
        raise RuntimeError(
            f"Could not resolve an exact commit SHA for {hf_model_id}"
        )

    return {
        "repo_id": model_info.id,
        "requested_revision": revision or "default",
        "commit_sha": model_info.sha,
        "last_modified": (
            model_info.last_modified.isoformat()
            if model_info.last_modified
            else None
        ),
        "private": model_info.private,
        "gated": model_info.gated,
        "library_name": model_info.library_name,
        "pipeline_tag": model_info.pipeline_tag,
    }


def update_hf_main_ref(
    snapshot_path: Path,
    commit_sha: str,
    revision: str | None,
) -> Path | None:
    """Update the local main reference for a downloaded main revision."""

    if revision not in (None, "main"):
        console.print(
            "[yellow]Skipping refs/main update: "
            "the requested revision is not main.[/yellow]"
        )
        return None

    # Resolve the repository cache directory from the snapshot path.
    repo_cache_dir = snapshot_path.parent.parent

    refs_dir = repo_cache_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    main_ref_path = refs_dir / "main"

    # Point main to the exact commit downloaded by this script.
    main_ref_path.write_text(
        f"{commit_sha}\n",
        encoding="utf-8",
    )

    console.print(
        f"[green]Updated Hugging Face main reference: "
        f"{main_ref_path} -> {commit_sha}[/green]"
    )

    return main_ref_path


def get_model_metadata(snapshot_path: Path) -> dict:
    """Read relevant model configuration metadata from a local snapshot."""

    config_path = snapshot_path / "config.json"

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


def main(
    hf_model_id: str,
    revision: str | None = None,
    cache_dir: str | None = None,
    report_path: str | None = None,
) -> None:
    """Download a Hugging Face model into the local cache."""

    # Resolve the requested revision before downloading.
    source_info = resolve_hf_revision(
        hf_model_id=hf_model_id,
        revision=revision,
    )

    commit_sha = source_info["commit_sha"]

    console.print(f"[green]Resolved commit SHA: {commit_sha}[/green]")

    # Download the complete repository at the immutable commit.
    console.print("\n[bold]Downloading Hugging Face model...[/bold]")

    snapshot_path = Path(
        snapshot_download(
            repo_id=hf_model_id,
            revision=commit_sha,
            cache_dir=cache_dir,
        )
    ).resolve()

    console.print(f"[green]Model downloaded: {snapshot_path}[/green]")

    # Update the local main reference when downloading the default revision.
    main_ref_path = update_hf_main_ref(
        snapshot_path=snapshot_path,
        commit_sha=commit_sha,
        revision=revision,
    )

    # Read metadata directly from the downloaded snapshot.
    model_metadata = get_model_metadata(snapshot_path)

    # Build download report.
    report = {
        "download_status": "success",
        "download_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_model": source_info,
        "model_metadata": model_metadata,
        "cache": {
            "snapshot_path": str(snapshot_path),
            "cache_dir": str(Path(cache_dir).resolve())
            if cache_dir
            else None,
        },
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "huggingface_hub_version": get_package_version(
                "huggingface-hub"
            ),
        },
    }

    # Save the report outside the managed Hugging Face cache.
    if report_path:
        output_report = Path(report_path).resolve()
    else:
        output_report = snapshot_path / "download_report.json"

    output_report.parent.mkdir(parents=True, exist_ok=True)

    with open(output_report, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    console.print(f"\nDownload report: {output_report}")
    console.print("\n[bold green]Download completed![/bold green]")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Download a Hugging Face model into the local cache."
    )

    parser.add_argument(
        "--hf-model-id",
        type=str,
        required=True,
        help="Hugging Face model repository ID.",
    )

    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Hugging Face revision (branch, tag or commit SHA).",
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Hugging Face cache directory. Defaults to the configured HF cache.",
    )

    parser.add_argument(
        "--report-path",
        type=str,
        default=None,
        help="Optional path for the JSON download report. Defaults to the configured HF cache.",
    )

    args = parser.parse_args()

    console.print(f"Arguments: {args}")

    main(
        hf_model_id=args.hf_model_id,
        revision=args.revision,
        cache_dir=args.cache_dir,
        report_path=args.report_path,
    )
