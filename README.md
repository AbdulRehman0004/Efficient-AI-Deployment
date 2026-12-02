# Efficient-AI-Deployment

Guides and scripts for deploying neural networks on edge accelerators.

## Contents

| Guide | What it covers |
|---|---|
| [`cookbooks/hailo-yolov8-custom-conversion`](cookbooks/hailo-yolov8-custom-conversion) | Converting a custom Ultralytics YOLOv8 detector to a Hailo-8 `.hef` with the Hailo Dataflow Compiler: ONNX parsing with explicit detection-head end nodes, calibration with fused NMS post-processing, and compilation. |

## Status

- The Hailo guide was written against Dataflow Compiler v3.32.0. It documents the conversion procedure and the configuration that custom detection heads need.
- Accuracy, latency and quantization-loss measurements are **not** included yet. They will be added only when measured on a publicly available model.
- The scripts are thin wrappers around the Hailo `ClientRunner` API and follow the parse, optimize and compile flow described in the [Hailo documentation](https://hailo.ai/developer-zone/documentation/).

## Requirements

- Hailo Dataflow Compiler (available from the Hailo Developer Zone; version used: 3.32.0)
- Python packages used by the scripts: `numpy`, `Pillow`

## Layout

```
cookbooks/
  hailo-yolov8-custom-conversion/
    README.md      overview
    tutorial.md    step-by-step guide
    scripts/       parse.py, calibrate.py, compile.py
    resources/     NMS configuration examples
```
