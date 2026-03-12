# Hailo YOLOv8 Custom Conversion

This cookbook shows how to take a custom Ultralytics YOLOv8 model and turn it into a deployable Hailo-8 pipeline using the Hailo Dataflow Compiler.

## What Is Included

- [`tutorial.md`](tutorial.md): problem statement, workflow, and deployment notes
- [`scripts/parse.py`](scripts/parse.py): parse ONNX into a HAR with explicit detection-head outputs
- [`scripts/calibrate.py`](scripts/calibrate.py): build a calibration set, attach NMS, and optimize the HAR
- [`scripts/compile.py`](scripts/compile.py): compile the quantized HAR into a `.hef`
- [`resources/`](resources): sample NMS configuration files

## Why This Exists

The Hailo Model Zoo covers standard models well, but custom YOLOv8 variants usually require manual control over output node selection and post-processing configuration. This cookbook turns that expert workflow into a reproducible sequence.

## Quick Start

1. Read [`tutorial.md`](tutorial.md).
2. Inspect your ONNX graph in Netron and confirm the correct output node names.
3. Run `scripts/parse.py`.
4. Update or choose the matching NMS JSON in [`resources/`](resources).
5. Run `scripts/calibrate.py`.
6. Run `scripts/compile.py`.
