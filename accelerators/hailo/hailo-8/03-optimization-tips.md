# Hailo-8 Optimization Tips

## Overview

This guide provides practical tips and techniques to optimize performance and efficiency when deploying models on Hailo-8 accelerators.

## Performance Optimization

### 1. Batch Size Optimization

```python
# Single image inference
latency = infer_single(image)  # ~5ms

# While Hailo-8 processes one frame, prepare the next
# Use async inference for better throughput
async def pipeline_inference(images):
    results = []
    for img in images:
        result = await infer_async(img)
        results.append(result)
    return results
```

### 2. Input Preprocessing

Offload preprocessing to CPU while GPU processes inference:

```python
from concurrent.futures import ThreadPoolExecutor
import numpy as np

class OptimizedPipeline:
    def __init__(self, model_path):
        self.hef = HEF(model_path)
        self.device = VDevice()
        self.preprocess_pool = ThreadPoolExecutor(max_workers=2)
    
    def preprocess(self, image):
        # Resize, normalize, etc.
        processed = cv2.resize(image, (224, 224))
        processed = processed.astype(np.float32) / 255.0
        return processed
    
    def infer_with_pipeline(self, images):
        # Preprocess next frame while inferring current
        preprocessed = list(self.preprocess_pool.map(self.preprocess, images))
        
        results = []
        for img in preprocessed:
            result = self.infer(img)
            results.append(result)
        return results
```

### 3. Memory Management

Minimize memory allocations in the inference loop:

```python
# Pre-allocate buffers
input_buffer = np.zeros((1, 3, 224, 224), dtype=np.float32)
output_buffer = np.zeros((1, 1000), dtype=np.float32)

def optimized_inference(image):
    # Reuse buffers
    np.copyto(input_buffer[0], preprocess(image))
    
    result = model.infer({"input": input_buffer})
    np.copyto(output_buffer, result["output"])
    
    return output_buffer
```

## Model Optimization

### 1. Network Architecture

Choose efficient architectures for edge deployment:

**Good Choices:**
- MobileNetV2/V3
- EfficientNet-Lite
- YOLOv5/v7/v8 (s/m variants)
- ResNet-18/34

**Consider Avoiding:**
- Very deep networks (ResNet-101+)
- Large transformer models
- Models with dynamic shapes

### 2. Operator Fusion

The Hailo compiler automatically fuses operations, but you can help:

```python
# Instead of separate operations
x = conv(input)
x = batch_norm(x)
x = relu(x)

# Fuse during training (PyTorch example)
model.eval()
torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']], inplace=True)
```

### 3. Reduce Model Complexity

```python
# Prune unnecessary layers
# Remove dropout layers (not needed for inference)
# Simplify output heads

def simplify_model(model):
    # Remove training-only components
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0  # Disable dropout
    return model
```

## Quantization Optimization

### 1. Quantization-Aware Training (QAT)

Train your model with quantization in mind:

```python
import torch.quantization as quant

# Add quantization stubs
model.qconfig = quant.get_default_qat_qconfig('fbgemm')
quant.prepare_qat(model, inplace=True)

# Train with quantization
for epoch in range(num_epochs):
    train_one_epoch(model, train_loader)

# Convert to quantized model
model.eval()
quant.convert(model, inplace=True)
```

### 2. Calibration Best Practices

```python
def create_calibration_dataset(train_loader, num_samples=500):
    """
    Select diverse, representative samples
    """
    calibration_data = []
    
    # Sample from different batches
    for i, (images, labels) in enumerate(train_loader):
        if len(calibration_data) >= num_samples:
            break
        
        # Ensure class diversity
        for img, label in zip(images, labels):
            if len(calibration_data) < num_samples:
                calibration_data.append(img.numpy())
    
    return np.array(calibration_data)
```

### 3. Mixed Precision

For critical layers that lose accuracy with INT8:

```python
# In optimization script (.alls)
# Keep sensitive layers in higher precision
quantization_param([first_conv], precision=int16)
quantization_param([final_fc], precision=int16)
# All other layers will use int8 by default
```

## Power Efficiency

### 1. Dynamic Frequency Scaling

```python
from hailo_platform import Device

# Adjust power mode based on workload
device = Device()
device.set_power_measurement(enable=True)

# High performance mode
device.set_throttling_state(False)

# Power-saving mode for low FPS scenarios
device.set_throttling_state(True)
```

### 2. Batch Inference Scheduling

```python
import time

def power_efficient_inference(image_stream, fps_target=30):
    frame_time = 1.0 / fps_target
    
    for image in image_stream:
        start = time.time()
        
        result = infer(image)
        
        # Sleep to maintain target FPS and save power
        elapsed = time.time() - start
        if elapsed < frame_time:
            time.sleep(frame_time - elapsed)
        
        yield result
```

## Streaming and Multi-Stream

### Handle Multiple Video Streams

```python
from hailo_platform import ConfigureParams, InferVStreams

class MultiStreamProcessor:
    def __init__(self, hef_path, num_streams=4):
        self.hef = HEF(hef_path)
        self.num_streams = num_streams
        
    def process_streams(self, stream_sources):
        with VDevice() as target:
            params = ConfigureParams.create_from_hef(
                self.hef, 
                interface=HailoStreamInterface.PCIe
            )
            
            network_group = target.configure(self.hef, params)[0]
            
            with InferVStreams(network_group) as infer:
                for frames in zip(*stream_sources):
                    # Process all streams in parallel
                    results = [infer.infer({"input": frame}) 
                              for frame in frames]
                    yield results
```

## Debugging and Profiling

### 1. Layer-by-Layer Analysis

```bash
# Generate detailed performance report
hailo profiler model.hef --output-dir profiling/

# Analyze bottlenecks
hailo analyzer model.hef --show-bottlenecks
```

### 2. Runtime Monitoring

```python
import time

class PerformanceMonitor:
    def __init__(self):
        self.frame_times = []
        
    def measure_inference(self, model, input_data):
        start = time.perf_counter()
        result = model.infer(input_data)
        end = time.perf_counter()
        
        inference_time = (end - start) * 1000  # ms
        self.frame_times.append(inference_time)
        
        return result, inference_time
    
    def get_stats(self):
        return {
            "mean_fps": 1000 / np.mean(self.frame_times),
            "p50_latency": np.percentile(self.frame_times, 50),
            "p95_latency": np.percentile(self.frame_times, 95),
            "p99_latency": np.percentile(self.frame_times, 99)
        }
```

## Best Practices Summary

1. **Model Selection**: Choose edge-optimized architectures
2. **Preprocessing**: Parallelize preprocessing with inference
3. **Memory**: Pre-allocate buffers, avoid allocations in loops
4. **Calibration**: Use 500-1000 diverse samples
5. **Quantization**: Apply QAT for better accuracy
6. **Testing**: Profile before and after optimizations
7. **Power**: Balance performance with power consumption
8. **Updates**: Keep HailoRT and SDK updated

## Performance Targets

| Model Type | Expected FPS (Hailo-8) | Latency |
|------------|------------------------|---------|
| MobileNetV2 | 200-300 FPS | ~3-5 ms |
| YOLOv5s | 100-150 FPS | ~7-10 ms |
| ResNet-50 | 150-200 FPS | ~5-7 ms |
| EfficientNet-B0 | 180-250 FPS | ~4-6 ms |

## Next Steps

- Review [Core Concepts](../../../concepts/)
- Explore [Example Implementations](examples/)
- Check [Quantization Details](../../../concepts/quantization.md)

## Resources

- [Hailo Performance Tuning Guide](https://hailo.ai/docs/performance-tuning/)
- [Hailo Model Zoo Benchmarks](https://github.com/hailo-ai/hailo_model_zoo)
- [Community Best Practices](https://community.hailo.ai/)
