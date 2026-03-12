# Custom YOLOv8s -> Hailo Dataflow Compiler (Hailo-8) Conversion Notes

This document explains the practical steps and caveats when converting a custom Ultralytics YOLOv8s model to Hailo's Dataflow Compiler pipeline, especially when you are not using the Hailo Model Zoo and need to control output nodes and post-processing yourself.

## Prerequisites

- Hailo Dataflow Compiler version: these notes were written against DFC `v3.32.0`.
- Ultralytics YOLOv8 environment to export `.pt` to `.onnx`.
- A graph viewer such as Netron to inspect input and output node names.
- A representative calibration dataset.

Operator support changes between SDK releases. Verify the Hailo user guide for the version you are actually deploying with.

## Problem

Ultralytics YOLOv8 performs decode and NMS logic after the detection head. Those steps are not always represented as supported neural-network layers inside the exported graph. If you stay on the exact Model Zoo path, Hailo already knows which nodes to expose and how to attach post-processing. Once you modify the architecture or layer naming, those defaults become unreliable.

The practical result is that custom YOLOv8s models often fail at the handoff between:

- selecting the correct pre-decode output nodes
- matching NMS config layer names to the parsed graph
- calibrating with representative images
- compiling a valid `.hef` for deployment

## Solution Overview

1. Export the trained model to ONNX.
2. Inspect the ONNX graph in Netron and identify the detection-head outputs you want to expose.
3. Parse the ONNX model into a HAR with those explicit output nodes.
4. Calibrate and optimize the parsed HAR with representative images and an NMS config that matches your decoder layer names.
5. Compile the quantized HAR into a deployable HEF.

## Operator Support Guidelines

Conversion success depends on whether your exported graph uses operations that Hailo DFC can actually parse and map. This is one of the main reasons custom YOLO variants fail even when the training-side model works correctly.

These notes were originally captured from the older accelerator-specific document and are worth keeping here because they help readers decide early whether a model is compatible or likely to require redesign.

### Usually Supported or Partially Supported

| Category / Operation | Support Level | Notes |
| --- | --- | --- |
| Conv1D / Conv2D / Conv3D | Full / Partial | Conv3D support is limited and release-dependent. |
| Depthwise / Group Conv | Full | Common convolution patterns are generally supported. |
| Deconvolution / Depthwise Deconv | Full | Subject to hardware-specific channel constraints. |
| Pooling (Max / Avg) | Full | Fixed kernel sizes are expected. |
| Dense | Full | Large flattened inputs can still hit compiler limits. |
| BatchNorm | Full | Supported as a graph op or fused pattern, but runtime BN statistics are not supported on-device. |
| Resize / Upsample | Partial | Nearest and bilinear are the main safe cases; settings matter. |
| SpaceToDepth / DepthToSpace | Partial | Supported only in constrained forms. |
| Elementwise arithmetic | Full | Add, sub, mul, div, min, and max are generally fine within supported broadcast patterns. |
| Reduce ops | Full | ReduceMax, ReduceMin, ReduceMean, ReduceSum, and related forms are commonly supported with axis restrictions. |
| ArgMax | Partial | Usually only valid as the final layer and under dimension limits. |
| Softmax / LogSoftmax | Partial | Placement in the graph matters. |
| Reshape / Transpose | Partial | Only specific reshape and transpose patterns are allowed. |
| External Pad | Full | Explicit padding layers are safer than relying on unsupported padding behavior. |
| Input normalization / scalar multiply | Full | Good candidates for model scripts or front-of-graph preprocessing. |
| OneHot | Partial | Limited support only. |
| L2 ops | Partial | ReduceL2 and L2 normalization depend on graph structure. |
| Pow / Square | Partial | Square is generally safer than arbitrary power operations. |
| RNN / LSTM / GRU | Partial | Support is constrained and often not relevant for YOLO workflows. |
| Multi-Head Attention | Partial | Supported only in limited translated forms. |
| MatMul | Partial | Usually only supported in specific contexts such as attention blocks. |
| Activations | Mixed | ReLU, Sigmoid, SiLU, Swish, Tanh, LeakyReLU, Mish, and several others are commonly supported; release notes still matter. |

### Usually Not Supported or High Risk

| Operation / Function | Why It Is Risky |
| --- | --- |
| AdaptiveAvgPool / AdaptiveMaxPool | Dynamic output sizing is a common incompatibility with static compilers. |
| General MatMul / Einsum | General tensor contractions are usually outside the supported path. |
| Dynamic control flow | Loops and conditionals are not a good fit for static graph compilation. |
| BatchNorm with runtime stats | On-device runtime stat updates are not supported. |
| Pre-quantized INT8 TFLite inputs | Hailo expects to control quantization itself. |
| Fused Softmax variants | Standalone forms are safer than fused graph variants. |
| Unsupported transpose patterns | Only a subset of dimension swaps are accepted. |
| Resize methods beyond nearest/bilinear | Bicubic and other variants are typically not safe. |
| DepthToSpace with invalid channel divisibility | Compiler constraints apply directly here. |
| ArgMax in non-final positions | Often rejected unless it is the final layer. |
| Conv3D outside the supported preview path | Frequently unsupported in practice. |
| Gather / Scatter / advanced indexing | Only narrow cases tend to work reliably. |
| Arithmetic like floor, ceil, round, mod, cumsum | These are common failure points in exported graphs. |
| NMS as ordinary graph logic | NMS is usually handled as post-processing, not as a standard compiled layer. |
| TensorFlow SAME padding assumptions | Explicit padding is safer than relying on framework semantics. |
| Very large convolution weights | Per-layer memory limits can block compilation. |
| Flatten into oversized dense inputs | Dense input size limits still apply. |
| Custom Lambda-style activations | Custom graph logic rarely survives conversion cleanly. |

### Practical Advice

- If your custom YOLO head introduces unusual tensor indexing, dynamic shape logic, or unsupported arithmetic, expect parser failures.
- If you are unsure whether an operation is supported, inspect the exported ONNX graph before spending time on calibration.
- Prefer explicit, simple graph patterns over clever post-processing embedded in the model.
- Treat Hailo's current user guide as the source of truth for your exact SDK version. These notes are guidelines, not a substitute for version-specific documentation.

## Repo Layout

- `scripts/parse.py`
- `scripts/calibrate.py`
- `scripts/compile.py`
- `resources/yolov8s_original_nms_config.json`
- `resources/yolov8s_modified_nms_config.json`
- `resources/README.md`

## Recommended Folder Name

The folder is named `hailo-yolov8-custom-conversion`.

That name is concise, searchable on GitHub, and accurate about both the hardware target and the deployment task. It also leaves room for future cookbooks with parallel names.

## Typical Usage

```bash
python cookbooks/hailo-yolov8-custom-conversion/scripts/parse.py \
  --onnx /path/to/model.onnx \
  --model-name yolov8s_custom \
  --output-dir /path/to/output

python cookbooks/hailo-yolov8-custom-conversion/scripts/calibrate.py \
  --images-dir /path/to/calibration/images \
  --har /path/to/output/parsed.har \
  --nms-config cookbooks/hailo-yolov8-custom-conversion/resources/yolov8s_modified_nms_config.json \
  --model-name yolov8s_custom \
  --output-dir /path/to/output

python cookbooks/hailo-yolov8-custom-conversion/scripts/compile.py \
  --har /path/to/output/yolov8s_custom_quantized.har \
  --model-name yolov8s_custom \
  --output-dir /path/to/output
```

## Notes

- `parse.py` exposes the detection head outputs. Override the default end nodes if your graph naming differs.
- `calibrate.py` writes the calibration tensor set and the generated `.alls` model script into the chosen output directory so the run is easier to inspect and reproduce.
- The NMS JSON files are examples only. You still need to confirm the `reg_layer` and `cls_layer` names against your parsed graph.
