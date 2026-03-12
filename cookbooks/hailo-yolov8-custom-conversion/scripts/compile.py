"""Compile a quantized HAR into a deployable Hailo HEF artifact."""

from __future__ import annotations

import argparse
from pathlib import Path

from hailo_sdk_client import ClientRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile a quantized Hailo HAR into a HEF file."
    )
    parser.add_argument("--har", required=True, help="Path to the quantized HAR file.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where compiled artifacts will be written.",
    )
    parser.add_argument(
        "--model-name",
        default="yolov8s_custom",
        help="Base filename used for generated outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    quantized_har_path = Path(args.har).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not quantized_har_path.is_file():
        raise FileNotFoundError(f"Quantized HAR file not found: {quantized_har_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    runner = ClientRunner(har=str(quantized_har_path))
    hef = runner.compile()

    hef_path = output_dir / f"{args.model_name}.hef"
    hef_path.write_bytes(hef)

    compiled_har_path = output_dir / f"{args.model_name}_compiled.har"
    runner.save_har(str(compiled_har_path))

    print("Compilation completed successfully.")
    print(f"HEF:          {hef_path}")
    print(f"Compiled HAR: {compiled_har_path}")


if __name__ == "__main__":
    main()
