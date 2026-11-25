"""Convert a directory of Parquet files into one JSONL file per dataset_name."""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


INPUT_DIR = Path(
    "/gpfs/projects/bsc88/data/"
    "01-raw-collections/latamgpt-corpus_mx_20260914"
)
OUTPUT_DIR = Path(
    "/gpfs/scratch/bsc88/bsc082280/data_dump/"
    "toy_latamgpt-corpus_mx_20260914_jsonl"
)

BATCH_SIZE = 10 #10_000
PROGRESS_EVERY_BATCHES = 10
EXPECTED_COLUMNS = [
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


def main() -> int:
    start_time = time.time()

    if not INPUT_DIR.is_dir():
        print(f"ERROR: Input directory does not exist: {INPUT_DIR}", file=sys.stderr)
        return 1

    parquet_files = sorted(INPUT_DIR.rglob("*.parquet"))
    if not parquet_files:
        print(f"ERROR: No Parquet files found in: {INPUT_DIR}", file=sys.stderr)
        return 1

    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Parquet files: {len(parquet_files)}")
    print(f"Batch size: {BATCH_SIZE:,}")

    # Validate the schema before creating output files.
    for parquet_path in parquet_files:
        parquet_file = pq.ParquetFile(parquet_path)
        columns = parquet_file.schema_arrow.names
        missing = [column for column in EXPECTED_COLUMNS if column not in columns]
        if missing:
            print(
                f"ERROR: {parquet_path} is missing required columns: {missing}",
                file=sys.stderr,
            )
            return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Refuse to overwrite existing JSONL files to protect previous output.
    existing_outputs = sorted(OUTPUT_DIR.glob("*.jsonl"))
    if existing_outputs:
        print(
            f"ERROR: Output directory already contains {len(existing_outputs)} "
            "JSONL file(s). Move or remove them before running this script; "
            "no output files were opened.",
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
                f"\n[{file_index}/{len(parquet_files)}] Reading {parquet_path.name}",
                flush=True,
            )
            parquet_file = pq.ParquetFile(parquet_path)

            for batch in parquet_file.iter_batches(
                columns=EXPECTED_COLUMNS,
                batch_size=BATCH_SIZE,
                use_threads=True,
            ):
                batch_count += 1
                records = batch.to_pylist()

                for record in records:
                    dataset_name = record["dataset_name"]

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

                    if dataset_name not in handles:
                        output_path = OUTPUT_DIR / f"{dataset_name}.jsonl"
                        handles[dataset_name] = output_path.open(
                            "w", encoding="utf-8", buffering=1024 * 1024
                        )
                        print(f"Created output: {output_path.name}", flush=True)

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

                if batch_count % PROGRESS_EVERY_BATCHES == 0:
                    elapsed = time.time() - start_time
                    print(
                        f"Progress: {read_rows:,} rows processed; "
                        f"{len(handles)} datasets; "
                        f"{elapsed / 60:.1f} minutes elapsed",
                        flush=True,
                    )

                # HACK: For testing, only process the first batch of the first Parquet file.
                break  # Remove this line to process all batches in the Parquet file.

    except Exception as exc:
        print(f"\nERROR: Conversion failed: {exc}", file=sys.stderr)
        print(
            "Partial JSONL files may exist in the output directory. "
            "Do not use them for training until the conversion is rerun "
            "successfully.",
            file=sys.stderr,
        )
        return 1
    finally:
        for handle in handles.values():
            handle.close()

    # Independently count lines in each generated file and verify the totals.
    print("\nVerifying output files...", flush=True)
    verification_errors = []
    verified_total = 0

    for dataset_name, expected_count in sorted(written_counts.items()):
        output_path = OUTPUT_DIR / f"{dataset_name}.jsonl"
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
    print("\nConversion summary")
    print(f"Parquet files read: {len(parquet_files)}")
    print(f"Datasets written: {len(written_counts)}")
    print(f"Rows read: {read_rows:,}")
    print(f"JSONL rows verified: {verified_total:,}")
    print(f"Elapsed time: {elapsed / 60:.1f} minutes")
    print(f"Output directory: {OUTPUT_DIR}")

    if verification_errors or verified_total != read_rows:
        print("ERROR: Output verification failed.", file=sys.stderr)
        for error in verification_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print("SUCCESS: All output line counts match the written record counts.")
    print("\nRecords per dataset:")
    for dataset_name, count in sorted(written_counts.items()):
        print(f"{dataset_name}: {count:,}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
