# Hailo-8 Model Conversion Guide

## Overview

This guide covers the process of converting trained models to Hailo Executable Format (HEF) for deployment on Hailo-8 accelerators.

## Dataflow Compiler

The Hailo Dataflow Compiler converts models from popular frameworks to optimized HEF files.

### Supported Frameworks

- TensorFlow / TensorFlow Lite
- PyTorch (via ONNX)
- Keras
- ONNX

## Prerequisites

### Install Hailo SDK

```bash
# Install Hailo Dataflow Compiler
pip install hailo-sdk-client

# Verify installation
hailo --version
```

### Prepare Your Model

Ensure your model is:
- Trained and validated
- Exported in a supported format (ONNX, TF SavedModel, etc.)
- Uses supported operations

## Conversion Workflow

### Step 1: Model Parsing

```bash
hailo parser onnx \
  --onnx model.onnx \
  --calib-dataset calibration_data/ \
  --hw-arch hailo8 \
  --output-name model.har
```

### Step 2: Model Optimization

```python
from hailo_sdk_client import ClientRunner

runner = ClientRunner(hw_arch="hailo8")

# Parse model
hn, npz = runner.translate_onnx_model(
    "model.onnx",
    "model",
    start_node_names=["input"],
    end_node_names=["output"],
    net_input_shapes={"input": [1, 3, 224, 224]}
)

# Optimize
runner.optimize(calib_dataset="calibration_data.npz")
```

### Step 3: Quantization

The Dataflow Compiler automatically quantizes your model to INT8:

```python
# Configure quantization
runner.load_model_script("model_optimization_config.alls")

# Compile with quantization
hef = runner.compile()
```

### Step 4: Generate HEF

```bash
hailo compiler model.har \
  --calib-data calibration_data.npz \
  --hw-arch hailo8 \
  --output-file model.hef
```

## Calibration Dataset

Prepare a representative calibration dataset:

```python
import numpy as np
from PIL import Image

def prepare_calibration_data(image_paths, output_path):
    calibration_data = []
    
    for img_path in image_paths:
        img = Image.open(img_path).resize((224, 224))
        img_array = np.array(img) / 255.0
        calibration_data.append(img_array)
    
    np.savez(output_path, data=np.array(calibration_data))

# Usage
image_list = ["img1.jpg", "img2.jpg", "img3.jpg"]
prepare_calibration_data(image_list, "calibration_data.npz")
```

## Model Optimization Script

Example `.alls` optimization script:

```python
# model_optimization_config.alls

normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])

# Quantization configuration
quantization_param([conv1], precision=int8)
quantization_param([fc1], precision=int8)

# Layer fusion
model_optimization_flavor(optimization_level=1)
```

## Validation

Compare the accuracy of the converted model:

```python
from hailo_platform import HEF, Device, VDevice, InferVStreams

# Load HEF
hef = HEF("model.hef")

# Run inference
with VDevice() as target:
    configured_network = hef.configure(target)[0]
    
    with InferVStreams(configured_network) as infer_pipeline:
        input_data = {"input": np.random.rand(1, 3, 224, 224)}
        result = infer_pipeline.infer(input_data)
        print(f"Output: {result}")
```

## Performance Analysis

Use the Hailo Profiler to analyze your model:

```bash
hailo profiler model.hef \
  --input-file test_input.bin \
  --output-dir profiling_results/
```

## Troubleshooting

### Unsupported Operations

If you encounter unsupported operations:
- Check the [supported operations list](https://hailo.ai/docs/supported-operations/)
- Consider model architecture modifications
- Use custom layer implementations

### Accuracy Degradation

If quantized model accuracy drops significantly:
- Increase calibration dataset size
- Use more representative calibration data
- Adjust quantization parameters
- Consider mixed precision (INT8/INT16)

### Compilation Errors

- Verify input shapes and data types
- Check for dynamic shapes (not supported)
- Ensure batch size is 1 (or specified)

## Best Practices

1. **Calibration Data**: Use 100-1000 representative samples
2. **Model Simplification**: Remove unnecessary operations before conversion
3. **Batch Processing**: Pre-process multiple models together
4. **Version Control**: Track HEF files alongside model checkpoints

## Next Steps

- Learn about [Optimization Tips](03-optimization-tips.md)
- Explore [Example Conversions](examples/)
- Review [Quantization Concepts](../../../concepts/quantization.md)

## Resources

- [Dataflow Compiler Documentation](https://hailo.ai/docs/dataflow-compiler/)
- [Model Zoo](https://github.com/hailo-ai/hailo_model_zoo)
- [Supported Operations](https://hailo.ai/docs/supported-operations/)
