# Quantization

## Overview

Quantization is the process of reducing the precision of a neural network's weights and activations, typically from 32-bit floating-point (FP32) to 8-bit integer (INT8) representations. This technique significantly reduces model size and improves inference speed with minimal accuracy loss.

## Why Quantization?

### Benefits

1. **Reduced Model Size**: 4x smaller models (FP32 → INT8)
2. **Faster Inference**: Integer operations are faster than floating-point
3. **Lower Memory Bandwidth**: Less data movement between memory and compute
4. **Power Efficiency**: Integer arithmetic consumes less energy
5. **Edge Deployment**: Enables deployment on resource-constrained devices

### Trade-offs

- Potential accuracy degradation (typically 0.5-2%)
- Requires calibration dataset
- Some operations may not quantize well
- Additional complexity in deployment pipeline

## Types of Quantization

### 1. Post-Training Quantization (PTQ)

Apply quantization after training is complete.

**Static PTQ**:
```python
import torch
from torch.quantization import quantize_dynamic

# Load trained model
model = MyModel()
model.load_state_dict(torch.load('model.pth'))

# Quantize
quantized_model = quantize_dynamic(
    model, 
    {torch.nn.Linear}, 
    dtype=torch.qint8
)
```

**Advantages**:
- No retraining required
- Quick implementation
- Good for many models

**Disadvantages**:
- May have higher accuracy drop
- Less control over quantization process

### 2. Quantization-Aware Training (QAT)

Simulate quantization during training.

```python
import torch
import torch.quantization as quant

model = MyModel()

# Configure quantization
model.qconfig = quant.get_default_qat_qconfig('fbgemm')
quant.prepare_qat(model, inplace=True)

# Train with quantization simulation
for epoch in range(num_epochs):
    train_epoch(model, train_loader)

# Convert to actual quantized model
model.eval()
quant.convert(model, inplace=True)
```

**Advantages**:
- Better accuracy preservation
- Model learns to compensate for quantization
- More robust

**Disadvantages**:
- Requires retraining
- More complex setup
- Longer development time

### 3. Dynamic Quantization

Weights are quantized, activations quantized dynamically at runtime.

```python
# PyTorch example
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.LSTM, torch.nn.Linear},
    dtype=torch.qint8
)
```

**Best for**: NLP models, RNNs, models with dynamic input sizes

## Quantization Schemes

### Symmetric Quantization

Values are mapped symmetrically around zero.

```
quantized_value = clip(round(value / scale), -128, 127)
dequantized_value = quantized_value * scale
```

**Characteristics**:
- Zero point is always 0
- Simpler implementation
- May waste representation range

### Asymmetric Quantization

Values use full range of quantized type.

```
quantized_value = clip(round(value / scale) + zero_point, 0, 255)
dequantized_value = (quantized_value - zero_point) * scale
```

**Characteristics**:
- Better range utilization
- More complex computation
- Better for ReLU outputs

## Per-Channel vs Per-Tensor

### Per-Tensor Quantization

Single scale and zero-point for entire tensor.

```python
scale = (max_val - min_val) / 255
zero_point = -min_val / scale
```

**Pros**: Simpler, faster
**Cons**: Less accurate for diverse weights

### Per-Channel Quantization

Different scale/zero-point for each output channel.

```python
for channel in range(num_channels):
    channel_min = weights[channel].min()
    channel_max = weights[channel].max()
    scale[channel] = (channel_max - channel_min) / 255
    zero_point[channel] = -channel_min / scale[channel]
```

**Pros**: Higher accuracy
**Cons**: More complex, slightly slower

## Calibration

Calibration determines optimal quantization parameters.

### Collecting Calibration Data

```python
import numpy as np

def collect_calibration_data(model, data_loader, num_batches=100):
    """
    Collect activation statistics for calibration
    """
    model.eval()
    
    activation_stats = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            if name not in activation_stats:
                activation_stats[name] = []
            activation_stats[name].append(output.detach().cpu().numpy())
        return hook
    
    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        hooks.append(module.register_forward_hook(hook_fn(name)))
    
    # Run calibration
    with torch.no_grad():
        for i, (images, _) in enumerate(data_loader):
            if i >= num_batches:
                break
            model(images)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    return activation_stats
```

### Calibration Methods

1. **Min-Max**: Use actual min/max values
   - Simple but sensitive to outliers
   
2. **Percentile**: Use 99th percentile
   - More robust to outliers
   
3. **Entropy (KL Divergence)**: Minimize information loss
   - More sophisticated
   - Better accuracy preservation

## Mixed Precision

Combine different precisions for different layers.

```python
# Example: Keep first and last layers in FP32, rest in INT8
quantization_config = {
    'first_conv': 'fp32',
    'conv_layers': 'int8',
    'final_fc': 'fp32'
}
```

**Strategy**:
- Input layers: Higher precision (INT16 or FP32)
- Middle layers: Lower precision (INT8)
- Output layers: Higher precision for numerical stability

## Quantization Best Practices

### 1. Start with Post-Training Quantization

```python
# Quick evaluation
ptq_model = quantize_ptq(model, calibration_data)
accuracy_drop = evaluate(ptq_model) - evaluate(model)

if accuracy_drop > threshold:
    # Move to QAT
    qat_model = train_with_qat(model)
```

### 2. Use Representative Calibration Data

- 100-1000 samples
- Cover all data distribution
- Include edge cases
- Balance class distribution

### 3. Layer-by-Layer Analysis

```python
def analyze_quantization_sensitivity(model, test_loader):
    """
    Identify sensitive layers
    """
    baseline_acc = evaluate(model, test_loader)
    
    sensitivity = {}
    for name, layer in model.named_modules():
        # Quantize single layer
        quantized = quantize_layer(layer)
        acc = evaluate(model, test_loader)
        sensitivity[name] = baseline_acc - acc
        
        # Restore
        restore_layer(layer)
    
    return sensitivity
```

### 4. Gradual Quantization

```python
# Start with higher precision
model_int16 = quantize(model, precision='int16')

# Evaluate and iterate
if acceptable_accuracy(model_int16):
    model_int8 = quantize(model_int16, precision='int8')
```

## Hardware-Specific Considerations

### Edge Devices (Hailo, Coral, NCS)

- Focus on INT8 quantization
- Use per-channel quantization
- Apply QAT for best results

### GPUs (NVIDIA)

- Support FP16, INT8
- TensorRT automatic quantization
- Mixed precision training (AMP)

### CPUs (Intel, ARM)

- INT8 via VNNI, ARM NEON
- Per-channel quantization important
- Consider dynamic quantization for flexibility

## Debugging Quantization Issues

### 1. Compare Intermediate Outputs

```python
def compare_layer_outputs(fp32_model, quantized_model, input_data):
    fp32_outputs = {}
    quant_outputs = {}
    
    # Collect outputs
    for name, layer in fp32_model.named_modules():
        fp32_outputs[name] = layer(input_data)
    
    for name, layer in quantized_model.named_modules():
        quant_outputs[name] = layer(input_data)
    
    # Compare
    for name in fp32_outputs:
        diff = np.abs(fp32_outputs[name] - quant_outputs[name]).mean()
        print(f"{name}: Mean absolute difference = {diff}")
```

### 2. Identify Problematic Layers

Layers with large accuracy drops when quantized:
- Batch normalization
- Concatenation layers
- Skip connections
- Sigmoid/Tanh activations

### 3. Solutions

- Keep problematic layers in higher precision
- Use QAT to adapt weights
- Adjust calibration method
- Add batch normalization fusion

## Tools and Frameworks

### TensorFlow

```python
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_saved_model('model')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen

quantized_tflite_model = converter.convert()
```

### PyTorch

```python
import torch.quantization

# QAT
model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
torch.quantization.prepare_qat(model, inplace=True)
```

### ONNX

```python
from onnxruntime.quantization import quantize_dynamic

quantize_dynamic(
    model_input='model.onnx',
    model_output='model_quantized.onnx',
    weight_type='u8'
)
```

## Evaluation Metrics

```python
def evaluate_quantization(original_model, quantized_model, test_loader):
    metrics = {
        'accuracy_drop': 0,
        'speedup': 0,
        'size_reduction': 0,
        'power_savings': 0
    }
    
    # Accuracy
    orig_acc = evaluate_accuracy(original_model, test_loader)
    quant_acc = evaluate_accuracy(quantized_model, test_loader)
    metrics['accuracy_drop'] = orig_acc - quant_acc
    
    # Speed
    orig_time = measure_inference_time(original_model)
    quant_time = measure_inference_time(quantized_model)
    metrics['speedup'] = orig_time / quant_time
    
    # Size
    orig_size = get_model_size(original_model)
    quant_size = get_model_size(quantized_model)
    metrics['size_reduction'] = (orig_size - quant_size) / orig_size
    
    return metrics
```

## Summary

Quantization is essential for efficient edge deployment:

1. **Start Simple**: PTQ first, then QAT if needed
2. **Calibrate Carefully**: Use representative data
3. **Monitor Accuracy**: Set acceptable thresholds
4. **Profile Performance**: Measure real-world impact
5. **Iterate**: Adjust based on results

## Resources

- [TensorFlow Quantization](https://www.tensorflow.org/model_optimization/guide/quantization)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)
- [ONNX Quantization](https://onnxruntime.ai/docs/performance/quantization.html)
- [Neural Network Quantization Paper](https://arxiv.org/abs/2103.13630)

## Related Topics

- [Memory Hierarchies](memory-hierarchies.md)
- [Power Efficiency](power-efficiency.md)
- [Tensor Operations](tensor-operations.md)
