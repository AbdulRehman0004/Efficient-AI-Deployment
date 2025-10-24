# Hardware-Cookbook

## How to Use This Repo
- Start with `Accelerators/hailo/hailo-8/tutorial_yolov8_conversion.md` for the high-level problem statement, solution walkthrough, and operator limitations for custom YOLOv8s → Hailo-8 conversions.
- For deeper background beyond this repo, refer to the official Hailo Dataflow Compiler tutorials and user guide that ship with the SDK release you are using.
- Move on to the Python utilities in `codes/` to replicate the pipeline: `parsing.py` → `calibrating_model.py` → `compilation.py`. Each script assumes `hailo_sdk_client` tooling and related dependencies are already installed.
- Update the hard-coded paths at the top of each script (ONNX export location, calibration dataset, output directory) before executing; they currently point to the author’s local project layout.
- Reference the JSON examples in `resources/` when adjusting post-processing: `yolov8s_original_nms_config.json` captures the baseline layer naming, and `yolov8s_modified_nms_config.json` shows how to adapt decoder identifiers after a model change.

## Requirements
- Python environment with `hailo_sdk_client`, `tensorflow`, `numpy`, and `Pillow`.
- Access to a representative calibration image set (~1024 images) and the ONNX export of your YOLOv8s variant.
- Hailo Dataflow Compiler documentation for your SDK version to confirm operator support.
