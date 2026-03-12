"""Parse a YOLOv8 ONNX export into a Hailo HAR with explicit detection-head outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from hailo_sdk_client import ClientRunner

DEFAULT_END_NODES = [
    "/model.22/cv2.0/cv2.0.2/Conv",
    "/model.22/cv3.0/cv3.0.2/Conv",
    "/model.22/cv2.1/cv2.1.2/Conv",
    "/model.22/cv3.1/cv3.1.2/Conv",
    "/model.22/cv2.2/cv2.2.2/Conv",
    "/model.22/cv3.2/cv3.2.2/Conv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse a YOLOv8 ONNX model into a Hailo HAR file."
    )
    parser.add_argument("--onnx", required=True, help="Path to the input ONNX model.")
    parser.add_argument(
        "--model-name",
        default="yolov8s_custom",
        help="Logical model name stored in the HAR.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the parsed HAR will be written.",
    )
    parser.add_argument(
        "--output-name",
        default="parsed.har",
        help="Output HAR filename.",
    )
    parser.add_argument(
        "--hw-arch",
        default="hailo8",
        choices=["hailo8", "hailo8r"],
        help="Target Hailo hardware architecture.",
    )
    parser.add_argument(
        "--start-node",
        default="images",
        help="Input node name in the ONNX graph.",
    )
    parser.add_argument(
        "--end-node",
        dest="end_nodes",
        action="append",
        help="Detection-head output node to expose. Pass multiple times to override defaults.",
    )
    parser.add_argument("--height", type=int, default=640, help="Network input height.")
    parser.add_argument("--width", type=int, default=640, help="Network input width.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    onnx_path = Path(args.onnx).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_har_path = output_dir / args.output_name
    end_nodes = args.end_nodes or DEFAULT_END_NODES

    runner = ClientRunner(hw_arch=args.hw_arch)
    runner.translate_onnx_model(
        str(onnx_path),
        args.model_name,
        start_node_names=[args.start_node],
        end_node_names=end_nodes,
        net_input_shapes={args.start_node: [1, 3, args.height, args.width]},
    )
    runner.save_har(str(output_har_path))

    print("Parsing completed successfully.")
    print(f"ONNX: {onnx_path}")
    print(f"HAR:  {output_har_path}")


if __name__ == "__main__":
    main()
