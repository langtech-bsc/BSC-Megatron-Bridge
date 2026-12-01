
#!/usr/bin/env python

"""Convert a directory of Parquet files into one JSONL file per dataset_name."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


DEFAULT_BATCH_SIZE = 10_000
DEFAULT_PROGRESS_EVERY_BATCHES = 10

DEFAULT_EXPECTED_COLUMNS = [
    "id",
    "text",
    "language",
    "text_length",
    "license",
    "country",
    "topic",
    "dataset_name",
]

SAFE_DATASET_NAME = re.compile(r"[A-Za-z0-9_-]+")


def main(
    input_dir: Path,
    output_dir: Path,
    batch_size: int,
    progress_every_batches: int,
    expected_columns: list[str],
) -> int:

    start_time = time.time()

    # Validate configuration.
    if batch_size <= 0:
        print(
            "ERROR: batch_size must be greater than zero.",
            file=sys.stderr,
        )
        return 1

    if progress_every_batches <= 0:
        print(
            "ERROR: progress_every_batches must be greater than zero.",
            file=sys.stderr,
        )
        return 1

    if not expected_columns:
        print(
            "ERROR: expected_columns cannot be empty.",
            file=sys.stderr,
        )
        return 1

    if len(expected_columns) != len(set(expected_columns)):
        print(
            "ERROR: expected_columns contains duplicates.",
            file=sys.stderr,
        )
        return 1

    # Validate input directory.
    if not input_dir.is_dir():
        print(
            f"ERROR: Input directory does not exist: {input_dir}",
            file=sys.stderr,
        )
        return 1

    parquet_files = sorted(input_dir.rglob("*.parquet"))

    if not parquet_files:
        print(
            f"ERROR: No Parquet files found in: {input_dir}",
            file=sys.stderr,
        )
        return 1

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Parquet files: {len(parquet_files)}")
    print(f"Batch size: {batch_size:,}")
    print(f"Progress every: {progress_every_batches} batches")
    print(f"Expected columns: {expected_columns}")

    # Validate all Parquet schemas before creating output files.
    print("\nValidating Parquet schemas...", flush=True)

    for parquet_path in parquet_files:
        parquet_file = pq.ParquetFile(parquet_path)
        columns = parquet_file.schema_arrow.names

        missing = [
            column
            for column in expected_columns
            if column not in columns
        ]

        if missing:
            print(
                f"ERROR: {parquet_path} is missing required columns: {missing}",
                file=sys.stderr,
            )
            return 1

    print("All Parquet schemas are valid.", flush=True)

    # Create output directory.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Refuse to overwrite existing JSONL files.
    existing_outputs = sorted(output_dir.glob("*.jsonl"))

    if existing_outputs:
        print(
            f"ERROR: Output directory already contains "
            f"{len(existing_outputs)} JSONL file(s). "
            "Move or remove them before running this script. "
            "No output files were opened.",
            file=sys.stderr,
        )
        return 1

    handles = {}
    written_counts = Counter()

    read_rows = 0
    batch_count = 0

    try:
        for file_index, parquet_path in enumerate(parquet_files, start=1):
            print(
                f"\n[{file_index}/{len(parquet_files)}] "
                f"Reading {parquet_path.name}",
                flush=True,
            )

            parquet_file = pq.ParquetFile(parquet_path)

            for batch in parquet_file.iter_batches(
                columns=expected_columns,
                batch_size=batch_size,
                use_threads=True,
            ):
                batch_count += 1
                records = batch.to_pylist()

                for record in records:
                    dataset_name = record.get("dataset_name")

                    # Validate dataset_name to prevent unsafe filenames.
                    if (
                        not isinstance(dataset_name, str)
                        or not dataset_name
                        or dataset_name in {".", ".."}
                        or SAFE_DATASET_NAME.fullmatch(dataset_name) is None
                    ):
                        raise ValueError(
                            f"Invalid dataset_name {dataset_name!r} "
                            f"found in {parquet_path.name}"
                        )

                    # Open one output file per dataset.
                    if dataset_name not in handles:
                        output_path = output_dir / f"{dataset_name}.jsonl"

                        handles[dataset_name] = output_path.open(
                            "w",
                            encoding="utf-8",
                            buffering=1024 * 1024,
                        )

                        print(
                            f"Created output: {output_path.name}",
                            flush=True,
                        )

                    # Write one JSON object per line.
                    handles[dataset_name].write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )

                    written_counts[dataset_name] += 1
                    read_rows += 1

                if batch_count % progress_every_batches == 0:
                    elapsed = time.time() - start_time

                    print(
                        f"Progress: {read_rows:,} rows processed; "
                        f"{len(handles)} datasets; "
                        f"{elapsed / 60:.1f} minutes elapsed",
                        flush=True,
                    )
                    
    except Exception as exc:
        print(
            f"\nERROR: Conversion failed: {exc}",
            file=sys.stderr,
        )

        print(
            "Partial JSONL files may exist in the output directory. "
            "Do not use them for training until the conversion is "
            "rerun successfully.",
            file=sys.stderr,
        )

        return 1

    finally:
        for handle in handles.values():
            handle.close()

    # Independently verify the number of lines in each output file.
    print("\nVerifying output files...", flush=True)

    verification_errors = []
    verified_total = 0

    for dataset_name, expected_count in sorted(written_counts.items()):
        output_path = output_dir / f"{dataset_name}.jsonl"

        actual_count = 0

        with output_path.open("r", encoding="utf-8") as handle:
            for _ in handle:
                actual_count += 1

        verified_total += actual_count

        if actual_count != expected_count:
            verification_errors.append(
                f"{output_path.name}: expected {expected_count:,}, "
                f"found {actual_count:,}"
            )

    elapsed = time.time() - start_time

    # Print conversion summary.
    print("\nConversion summary")
    print("------------------")
    print(f"Parquet files read: {len(parquet_files)}")
    print(f"Batches processed: {batch_count:,}")
    print(f"Datasets written: {len(written_counts)}")
    print(f"Rows read: {read_rows:,}")
    print(f"JSONL rows verified: {verified_total:,}")
    print(f"Elapsed time: {elapsed / 60:.1f} minutes")
    print(f"Output directory: {output_dir}")

    if verification_errors or verified_total != read_rows:
        print(
            "ERROR: Output verification failed.",
            file=sys.stderr,
        )

        for error in verification_errors:
            print(f"  - {error}", file=sys.stderr)

        return 1

    print(
        "\nSUCCESS: All output line counts match "
        "the written record counts."
    )

    print("\nRecords per dataset:")

    for dataset_name, count in sorted(written_counts.items()):
        print(f"{dataset_name}: {count:,}")

    return 0


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Convert a directory of Parquet files into separate "
            "JSONL files, one per dataset_name."
        )
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Input directory containing the Parquet corpus.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for the generated JSONL files.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Number of rows per Parquet batch (default: {DEFAULT_BATCH_SIZE}).",
    )

    parser.add_argument(
        "--progress-every-batches",
        type=int,
        default=DEFAULT_PROGRESS_EVERY_BATCHES,
        help=(
            "Print progress every N batches "
            f"(default: {DEFAULT_PROGRESS_EVERY_BATCHES})."
        ),
    )

    parser.add_argument(
        "--expected-columns",
        nargs="+",
        default=DEFAULT_EXPECTED_COLUMNS,
        help="Required Parquet columns.",
    )

    args = parser.parse_args()

    print(f"Arguments: {args}", flush=True)

    main(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        progress_every_batches=args.progress_every_batches,
        expected_columns=args.expected_columns,
    )
