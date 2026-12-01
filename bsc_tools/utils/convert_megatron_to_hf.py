#!/usr/bin/env python3
"""Export a Megatron-Bridge checkpoint to a complete Hugging Face model directory."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

LOG = logging.getLogger("export_megatron_to_hf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a Megatron-Bridge checkpoint to Hugging Face format, "
            "including model configuration and tokenizer assets."
        )
    )
    parser.add_argument(
        "--megatron-path",
        type=Path,
        required=True,
        help="Path to the Megatron checkpoint iteration directory (for example iter_0001000).",
    )
    parser.add_argument(
        "--hf-model",
        type=str,
        required=True,
        help="Original Hugging Face model ID or local directory used as the export reference.",
    )
    parser.add_argument(
        "--hf-path",
        type=Path,
        required=True,
        help="Destination directory for the exported Hugging Face model.",
    )
    parser.add_argument(
        "--source-path",
        type=Path,
        default=None,
        help=(
            "Optional local directory containing the original Hugging Face model files. "
            "Use this when the original model includes files that should be copied to the export."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow loading custom model/tokenizer code from the Hugging Face reference.",
    )
    
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    if not args.megatron_path.is_dir():
        raise FileNotFoundError(
            f"Megatron checkpoint directory does not exist: {args.megatron_path}"
        )

    if args.source_path is not None and not args.source_path.is_dir():
        raise FileNotFoundError(f"Source model directory does not exist: {args.source_path}")

    if args.hf_path.exists() and any(args.hf_path.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {args.hf_path}. "
            "Choose a new directory to avoid mixing files from different exports."
        )

    args.hf_path.mkdir(parents=True, exist_ok=True)


def validate_export(output_dir: Path, trust_remote_code: bool) -> None:
    config_path = output_dir / "config.json"
    if not config_path.is_file():
        raise RuntimeError("Export is missing config.json")

    weight_files = sorted(output_dir.glob("*.safetensors"))
    if not weight_files:
        raise RuntimeError("Export contains no .safetensors model weight files")

    tokenizer_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "vocab.txt",
        "spiece.model",
        "tokenizer.model",
    ]
    if not any((output_dir / name).is_file() for name in tokenizer_files):
        raise RuntimeError(
            "No recognizable tokenizer files were found in the export directory"
        )

    # Verify that Transformers can read the exported tokenizer and model config.
    from transformers import AutoConfig, AutoTokenizer

    AutoConfig.from_pretrained(output_dir, trust_remote_code=trust_remote_code)
    AutoTokenizer.from_pretrained(output_dir, trust_remote_code=trust_remote_code)

    index_path = output_dir / "model.safetensors.index.json"
    if index_path.exists():
        LOG.info("Found sharded checkpoint index: %s", index_path.name)

    LOG.info("Export validation passed")
    LOG.info("Safetensors files: %d", len(weight_files))
    LOG.info("Total weight-file size: %.2f GiB", sum(p.stat().st_size for p in weight_files) / 2**30)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        validate_inputs(args)

        LOG.info("Megatron checkpoint: %s", args.megatron_path)
        LOG.info("HF reference model: %s", args.hf_model)
        LOG.info("HF output directory: %s", args.hf_path)

        from megatron.bridge import AutoBridge

        bridge = AutoBridge.from_hf_pretrained(
            args.hf_model,
            trust_remote_code=args.trust_remote_code,
        )

        export_kwargs = {
            "show_progress": True,
            "strict": True,
        }
        if args.source_path is not None:
            export_kwargs["source_path"] = str(args.source_path)

        bridge.export_ckpt(
            megatron_path=str(args.megatron_path),
            hf_path=str(args.hf_path),
            **export_kwargs,
        )

        validate_export(args.hf_path, args.trust_remote_code)

        LOG.info("Hugging Face export completed successfully: %s", args.hf_path)
        return 0

    except Exception:
        LOG.exception("Megatron-to-Hugging-Face conversion failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
