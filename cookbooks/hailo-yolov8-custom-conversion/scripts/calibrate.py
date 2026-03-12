"""Generate a calibration set and optimize a parsed YOLOv8 HAR for Hailo deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from hailo_sdk_client import ClientRunner

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate and optimize a parsed YOLOv8 HAR for Hailo."
    )
    parser.add_argument(
        "--images-dir",
        required=True,
        help="Directory containing representative calibration images.",
    )
    parser.add_argument("--har", required=True, help="Path to the parsed HAR file.")
    parser.add_argument(
        "--nms-config",
        required=True,
        help="Path to the NMS config JSON matching the parsed decoder layer names.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where optimization artifacts will be written.",
    )
    parser.add_argument(
        "--model-name",
        default="yolov8s_custom",
        help="Base filename used for generated outputs.",
    )
    parser.add_argument(
        "--hw-arch",
        default="hailo8",
        choices=["hailo8", "hailo8r"],
        help="Target Hailo hardware architecture.",
    )
    parser.add_argument("--height", type=int, default=640, help="Calibration image height.")
    parser.add_argument("--width", type=int, default=640, help="Calibration image width.")
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit on the number of calibration images to load.",
    )
    return parser.parse_args()


def preprocess_image(image_path: Path, width: int, height: int) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((width, height), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (width, height))
    offset_x = (width - image.width) // 2
    offset_y = (height - image.height) // 2
    canvas.paste(image, (offset_x, offset_y))
    return np.asarray(canvas, dtype=np.float32)


def collect_images(images_dir: Path, max_images: int | None) -> list[Path]:
    image_paths = sorted(
        path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No calibration images found in {images_dir}")
    if max_images is not None:
        image_paths = image_paths[:max_images]
    return image_paths


def write_model_script(script_path: Path, nms_config_path: Path) -> None:
    lines = [
        "normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])\n",
        f'nms_postprocess("{nms_config_path}", meta_arch=yolov8, engine=cpu)\n',
    ]
    script_path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir).expanduser().resolve()
    parsed_har_path = Path(args.har).expanduser().resolve()
    nms_config_path = Path(args.nms_config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not images_dir.is_dir():
        raise NotADirectoryError(f"Calibration directory not found: {images_dir}")
    if not parsed_har_path.is_file():
        raise FileNotFoundError(f"Parsed HAR file not found: {parsed_har_path}")
    if not nms_config_path.is_file():
        raise FileNotFoundError(f"NMS config file not found: {nms_config_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = collect_images(images_dir, args.max_images)

    calib_dataset = np.stack(
        [preprocess_image(path, args.width, args.height) for path in image_paths]
    ).astype(np.float32)

    calib_set_path = output_dir / f"{args.model_name}_calib_set.npy"
    np.save(calib_set_path, calib_dataset)

    model_script_path = output_dir / f"{args.model_name}.alls"
    write_model_script(model_script_path, nms_config_path)

    runner = ClientRunner(hw_arch=args.hw_arch, har=str(parsed_har_path))
    runner.load_model_script(str(model_script_path))
    runner.optimize(calib_dataset)

    quantized_har_path = output_dir / f"{args.model_name}_quantized.har"
    runner.save_har(str(quantized_har_path))

    print("Calibration and optimization completed successfully.")
    print(f"Images used:     {len(image_paths)}")
    print(f"Calibration set: {calib_set_path}")
    print(f"Model script:    {model_script_path}")
    print(f"Quantized HAR:   {quantized_har_path}")


if __name__ == "__main__":
    main()
