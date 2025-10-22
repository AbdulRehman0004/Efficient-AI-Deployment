-- Things to be discussed:

Pre-requists:
Download the latest DataFlow compiler file from the hailo software developer website 

Problem without using ModelZoo:
In the Ultralytics Yolov8s, after the detection head the output is post-process the raw data and we utlized the nms for final results. The part of the model that process the raw output contain functions that cannot be directly convertable if it not contain in neural network it selfs. To be specific The sub() function in the layer that process raw output is not convertable. So, when we used model zoo it has this information already default so it knows which layer to skip for yolov8s and what nodes need to be declared as output nodes during parser. But if you want to make some changes in the architecture you may cannot directly use the model zoo because it doesn't have correct information of your modified model. You will need to process it by yourself.

Solution to do it:

The solution to overcome these type of challenges is to use codes to convert the custom models. I will explain for yolov8s but you can use the same concepts for many other models. 
First we will convert the custom_yolov8s.pt to custom_yolov8s.onnx using ultralytics.
Then we will use the neutron.app to check the output nodes and for yolov8s we know that it would be detect head 6 nodes. The names are  start_node_names=['images'] and end_node_names=["/model/model.22/cv2.0/cv2.0.2/Conv', '/model/model.22/cv3.0/cv3.0.2/Conv', '/model/model.22/cv2.1/cv2.1.2/Conv','/model/model.22/cv3.1/cv3.1.2/Conv', '/model/model.22/cv2.2/cv2.2.2/Conv', '/model/model.22/cv3.2/cv3.2.2/Conv'"]. 
To deal the rest of the things such as normalization, if we need some architectural changes many operations are given need to refer the documentation of data flow compiler hailo8, add nms layer. We can do all of it using the model script that we will use at the time of optimization and callibration.

During optimization we need to callibrate it and the minimum images that are suggested will be 1024. And than we can also compare score before and after optimization. 

After it, the hef conversion has been made.
                     

Challenges and Limitation:
While to see what model can be convert the hailo dataflow compiler document need to be go through. They have mentioned that what are the functions of torch or tf are converstable and what are activation functions are available. 
# Custom YOLOv8s → Hailo Dataflow Compiler (Hailo-8) Conversion Notes

This document explains the practical steps and caveats when converting a **custom Ultralytics YOLOv8s** model to Hailo’s **Dataflow Compiler (DFC)** pipeline—especially when you are **not** using the Hailo Model Zoo and need to control output nodes and post-processing yourself.

---

## Prerequisites

- **Hailo Dataflow Compiler (DFC) version:**  
  These instructions are based on **Hailo Dataflow Compiler v3.32.0**.  
  > ⚠️ Operator and layer support can change across releases.  
  > Always confirm with the *current Hailo DFC User Guide* when upgrading.
- Download the latest compiler package from the [Hailo Developer website](https://hailo.ai/developer-zone/software-tools/).
- Ultralytics YOLOv8 environment to export `.pt` → `.onnx`.
- A model graph viewer such as **Netron** to inspect input/output node names.
- A representative calibration dataset (see “Optimization & Calibration”).

---

## Problem (When Not Using Model Zoo)

**Ultralytics YOLOv8s** performs **post-processing** after the detection head (e.g., bbox decoding, score calculation, and **NMS**). Those steps are **not native neural layers**; they are usually implemented with tensor ops and Python/Torch code (e.g., `sub()`, `exp()`, `log()`, custom decode, etc.).  

- These **post-processing functions are not directly convertible** into Hailo graph layers if they do **not** exist in the network graph itself.  
- **Hailo Model Zoo** contains model-specific parsing metadata (e.g., which nodes to **skip** and which nodes to **expose as outputs** for YOLOv8s).  
  If you **modify** the architecture, the default Zoo metadata may become **invalid**, and you must manually configure outputs and post-processing.

**In short:**  
Custom or modified YOLOv8s heads require you to select correct output nodes (pre-NMS / pre-decode) and handle post-processing separately.

---

## Solution Overview

1. **Export to ONNX**
   - Convert your model:  
     `custom_yolov8s.pt` → `custom_yolov8s.onnx` using the Ultralytics export command.

2. **Inspect and Select Output Nodes**
   - Open the ONNX model in **Netron**.
   - Verify node names:
     ```python
     start_node_names = ['images']
     end_node_names = [
       '/model/model.22/cv2.0/cv2.0.2/Conv',
       '/model/model.22/cv3.0/cv3.0.2/Conv',
       '/model/model.22/cv2.1/cv2.1.2/Conv',
       '/model/model.22/cv3.1/cv3.1.2/Conv',
       '/model/model.22/cv2.2/cv2.2.2/Conv',
       '/model/model.22/cv3.2/cv3.2.2/Conv'
     ]
     ```
   - These correspond to the **six YOLOv8s detection heads** at different scales.

3. **Model Script for Optimization**
   - Use a model script during optimization/calibration to:
     - Set input/output nodes.
     - Apply normalization.
     - Add or modify supported operations (refer to DFC documentation).
     - Define or attach an **NMS layer** for post-processing (if applicable).

4. **Optimization & Calibration**
   - Use **~1024 calibration images** (minimum recommended).
   - Compare accuracy metrics **before and after** optimization.

5. **Compilation**
   - Once optimized, convert the model to the **HEF** file for deployment on the Hailo-8 device.

---

## Challenges & Limitations (What to Check)

Conversion success depends on which operators your model uses.  
Consult the **Hailo DFC v3.32.0 User Guide** for the exact supported and restricted operators summarized below.

### ✅ Supported and Partially Supported Operations

| **Category / Operation**                   | **Support Level**   | **Comments / Conditions**                                                                                                                                                                                                                      |
| ------------------------------------------ | ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Conv1D / Conv2D / Conv3D**               | ✅ Full / ⚠️ Partial | Conv3D is *preview*; must use rank-4 I/O inside 2D model, last Conv3D → 1 ch + Squeeze + 2D op                                                                                                                                                 |
| **Depthwise / Group Conv**                 | ✅ Full              | TF parsing pattern (parallel conv + concat); OF % 8 = 0 or < 8 per group                                                                                                                                                                       |
| **Deconvolution / Depthwise Deconv**       | ✅ Full              | Same output-feature constraints                                                                                                                                                                                                                |
| **Pooling (Max / Avg)**                    | ✅ Full              | Fixed kernel sizes only                                                                                                                                                                                                                        |
| **Dense (Fully Connected)**                | ✅ Full              | Flattened height ≤ 255 rows when after Conv/Pool                                                                                                                                                                                               |
| **BatchNorm**                              | ✅ Full              | Supported / fused; runtime BN stats on device **not supported**                                                                                                                                                                                |
| **Resize / Upsample**                      | ⚠️ Partial          | Nearest & Bilinear only; strict `align_corners` / `half_pixel` combos; two NN-only broadcast cases                                                                                                                                             |
| **SpaceToDepth / DepthToSpace**            | ⚠️ Partial          | DCR & CRD modes ok; requires `IF % (BW×BH)==0`; Focus(2×2) supported                                                                                                                                                                           |
| **Elementwise Add/Sub/Mul/Div/Min/Max**    | ✅ Full              | Four broadcast patterns only; bias adds fused                                                                                                                                                                                                  |
| **Reduce (Max/Min/Mean/Sum/SumSquare/L2)** | ✅ Full              | Axis limits; Mean → AvgPool if spatial                                                                                                                                                                                                         |
| **ArgMax**                                 | ⚠️ Partial          | Only last layer; input 4-D; ≤ 64 features                                                                                                                                                                                                      |
| **Softmax / LogSoftmax**                   | ⚠️ Partial          | Softmax in 3 placements only; LogSoftmax decomposed                                                                                                                                                                                            |
| **Reshape / Transpose**                    | ⚠️ Partial          | Enumerated reshape forms; Transpose only W↔Col, H↔W, H↔F; < 1.5 MB                                                                                                                                                                             |
| **External Pad**                           | ✅ Full              | Explicit padding layer supported                                                                                                                                                                                                               |
| **Input Normalization / Scalar Multiply**  | ✅ Full              | Supported as first/scalar layer                                                                                                                                                                                                                |
| **OneHot**                                 | ⚠️ Partial          | Axis = −1 only (preview)                                                                                                                                                                                                                       |
| **L2 Ops**                                 | ⚠️ Partial          | ReduceL2 & L2Normalization ok; ReduceL2 only after rank-4                                                                                                                                                                                      |
| **Pow / Square**                           | ⚠️ Partial          | Square ok; Pow only exponent = 2 or fraction < 1                                                                                                                                                                                               |
| **RNN / LSTM / GRU**                       | ⚠️ Partial          | Unrolled; no feedback loops; long seq degrade performance                                                                                                                                                                                      |
| **Multi-Head Attention**                   | ⚠️ Partial          | Not atomic ONNX op; entire block translated (reshape → MHA → reshape)                                                                                                                                                                          |
| **MatMul**                                 | ⚠️ Partial          | Supported only inside Multi-Head Attention                                                                                                                                                                                                     |
| **Activations**                            | ✅ Full / ⚠️ Partial | Supported: Abs, Clip/Min/Max/Clamp, Delta, Elu, Exp, Equal, GELU (preview), Greater, HardSigmoid, HardSwish (preview), LeakyReLU, Less, Linear, Log, Mish, PReLU, ReLU, ReLU6, Sigmoid, SiLU, Softplus, Softsign, Sqrt, Swish, Tanh, Threshold |

---

### ❌ Not Supported (and Why)

| **Operation / Function**                         | **Reason / Limitation**                                                                                               |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| **AdaptiveAvgPool / AdaptiveMaxPool**            | Dynamic output size → compiler requires static shapes                                                                 |
| **General MatMul / Einsum**                      | Only inside MHA; general tensor contractions not parsed                                                               |
| **Dynamic control ops**                          | Loops / conditionals unsupported (static graph compiler)                                                              |
| **BatchNorm (runtime stats)**                    | On-device stat calculation not supported                                                                              |
| **Pre-quantized TFLite (INT8)**                  | Only FP16/FP32 TFLite accepted; Hailo handles quantization                                                            |
| **Softmax (fused variants)**                     | Only stand-alone placements supported; fused forms fail                                                               |
| **Transpose (unlisted swaps)**                   | Only W↔Col, H↔W, H↔F allowed; others unsupported                                                                      |
| **Resize (other methods)**                       | Only Nearest / Bilinear supported; no Bicubic etc.                                                                    |
| **DepthToSpace (non-divisible)**                 | Requires `IF % (BW×BH)==0`                                                                                            |
| **ArgMax (non-final)**                           | Must be last layer (4-D, ≤64 features)                                                                                |
| **Conv3D (outside preview)**                     | Unsupported if not inside 2D model flow                                                                               |
| **Gather / Scatter / Advanced Indexing**         | Only limited Slice / StridedSlice / Gather forms                                                                      |
| **Arithmetic (floor, ceil, round, mod, cumsum)** | Absent from supported lists                                                                                           |
| **NMS (as layer)**                               | Post-processing only; not in graph                                                                                    |
| **TensorFlow SAME Padding**                      | Non-symmetric; must use explicit `tf.pad` + VALID conv                                                                |
| **Conv weights > 8 MB**                          | Per-layer weight limit exceeded                                                                                       |
| **Flatten (height > 255)**                       | Dense flatten height limited to 255                                                                                   |
| **Unsupported Activations**                      | SELU, CELU, SoftShrink, HardShrink, TanhShrink, ReluN, custom Lambda, dynamic param activations — absent from Table 3 |

---

## Notes & Tips

- These notes are validated with **Hailo Dataflow Compiler v3.32.0**.  
  Future compiler versions may expand or deprecate supported operators—**always verify with the latest User Guide** before deployment.
- For YOLOv8s, expose **detection head Conv outputs** and perform **decode + NMS** externally (or via Hailo post-processing if configured).
- Keep your ONNX export minimal and consistent (`do_constant_folding=False` if needed).
- Calibrate with **diverse data (~1024+ images)** for stable optimization results.

---

**License / Acknowledgments**  
- Ultralytics YOLOv8  
- Hailo Dataflow Compiler (Hailo-8)
