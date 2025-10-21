# Power Efficiency

## Overview

Power efficiency is critical for edge AI deployment, battery-powered devices, and large-scale data centers. This guide covers techniques to minimize energy consumption while maintaining performance.

## Power Fundamentals

### Energy vs Power

```
Power (W) = Energy (J) / Time (s)
Energy = Power × Time

For neural networks:
Energy per Inference = Average Power × Inference Time
```

### Components of Power Consumption

```
Total Power = Static Power + Dynamic Power

Static Power: Leakage current (always present when powered)
Dynamic Power: P = α × C × V² × f
  α = switching activity factor
  C = capacitance
  V = voltage
  f = frequency
```

## Power Measurement

### 1. Software-Based Monitoring

```python
import time
import psutil

class PowerMonitor:
    """
    Monitor system power consumption
    """
    def __init__(self):
        self.measurements = []
        
    def measure_inference_energy(self, model, input_data, num_runs=100):
        """
        Estimate energy consumption for inference
        """
        # Get initial state
        start_time = time.time()
        
        # Run inference
        for _ in range(num_runs):
            output = model.infer(input_data)
        
        end_time = time.time()
        elapsed = end_time - start_time
        
        # Calculate metrics
        avg_inference_time = elapsed / num_runs
        
        return {
            'total_time': elapsed,
            'avg_inference_time': avg_inference_time,
            'throughput': num_runs / elapsed
        }
```

### 2. Hardware Power Monitoring

```python
# NVIDIA GPU power monitoring
import pynvml

class GPUPowerMonitor:
    def __init__(self):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    
    def get_power_usage(self):
        """
        Get current GPU power usage in watts
        """
        power_mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)
        return power_mw / 1000.0
    
    def measure_inference_energy(self, inference_fn):
        """
        Measure energy consumed during inference
        """
        power_samples = []
        
        start_time = time.time()
        
        # Sample power during inference
        def power_sampling_thread():
            while not done:
                power_samples.append(self.get_power_usage())
                time.sleep(0.01)  # 10ms sampling
        
        done = False
        import threading
        sampler = threading.Thread(target=power_sampling_thread)
        sampler.start()
        
        # Run inference
        result = inference_fn()
        
        done = True
        sampler.join()
        end_time = time.time()
        
        # Calculate energy
        elapsed = end_time - start_time
        avg_power = sum(power_samples) / len(power_samples)
        energy_j = avg_power * elapsed
        
        return {
            'energy_j': energy_j,
            'avg_power_w': avg_power,
            'time_s': elapsed,
            'result': result
        }
    
    def __del__(self):
        pynvml.nvmlShutdown()
```

### 3. Edge Device Power Monitoring

```python
# For Raspberry Pi or similar devices
class EdgePowerMonitor:
    """
    Monitor power on edge devices using INA219 sensor
    """
    def __init__(self):
        try:
            from ina219 import INA219
            self.ina = INA219(shunt_ohms=0.1, address=0x40)
            self.ina.configure()
        except ImportError:
            print("ina219 library not installed")
    
    def get_power(self):
        """
        Get current power consumption in watts
        """
        return self.ina.power() / 1000.0  # Convert mW to W
    
    def get_current(self):
        """
        Get current draw in amps
        """
        return self.ina.current() / 1000.0  # Convert mA to A
```

## Power Optimization Techniques

### 1. Dynamic Voltage and Frequency Scaling (DVFS)

```python
class DVFSController:
    """
    Control CPU frequency to balance power and performance
    """
    def __init__(self):
        self.available_freqs = self.get_available_frequencies()
        
    def get_available_frequencies(self):
        """
        Get available CPU frequencies (Linux)
        """
        try:
            with open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_frequencies') as f:
                freqs = [int(x) for x in f.read().split()]
            return sorted(freqs)
        except:
            return []
    
    def set_frequency(self, freq_khz):
        """
        Set CPU frequency
        """
        # Requires root permissions
        for cpu in range(psutil.cpu_count()):
            freq_file = f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_setspeed'
            try:
                with open(freq_file, 'w') as f:
                    f.write(str(freq_khz))
            except:
                pass
    
    def adaptive_frequency(self, workload):
        """
        Adjust frequency based on workload
        """
        if workload == 'high':
            self.set_frequency(max(self.available_freqs))
        elif workload == 'medium':
            mid_idx = len(self.available_freqs) // 2
            self.set_frequency(self.available_freqs[mid_idx])
        else:  # low
            self.set_frequency(min(self.available_freqs))
```

### 2. Batch Size Optimization

```python
def find_optimal_batch_size(model, power_monitor, target_fps=30):
    """
    Find batch size that minimizes energy per frame
    """
    batch_sizes = [1, 2, 4, 8, 16, 32]
    results = []
    
    for batch_size in batch_sizes:
        input_data = create_batch(batch_size)
        
        # Measure energy
        metrics = power_monitor.measure_inference_energy(
            lambda: model.infer(input_data)
        )
        
        energy_per_frame = metrics['energy_j'] / batch_size
        throughput = batch_size / metrics['time_s']
        
        results.append({
            'batch_size': batch_size,
            'energy_per_frame': energy_per_frame,
            'throughput': throughput,
            'latency': metrics['time_s']
        })
        
        # Stop if we exceed latency budget
        if throughput < target_fps:
            break
    
    # Find minimum energy per frame
    optimal = min(results, key=lambda x: x['energy_per_frame'])
    return optimal
```

### 3. Model Pruning

Remove unnecessary weights to reduce computation.

```python
import numpy as np

def magnitude_pruning(weights, sparsity=0.5):
    """
    Prune weights with smallest magnitude
    """
    threshold = np.percentile(np.abs(weights), sparsity * 100)
    mask = np.abs(weights) > threshold
    return weights * mask

def structured_pruning(model, layer_sparsity=0.3):
    """
    Remove entire channels/filters
    """
    for layer in model.layers:
        if hasattr(layer, 'weight'):
            # Calculate channel importance
            channel_norms = np.linalg.norm(
                layer.weight.reshape(layer.weight.shape[0], -1),
                axis=1
            )
            
            # Prune least important channels
            num_to_prune = int(len(channel_norms) * layer_sparsity)
            threshold = np.sort(channel_norms)[num_to_prune]
            
            mask = channel_norms > threshold
            layer.weight = layer.weight[mask]
    
    return model
```

### 4. Quantization for Power

Lower precision reduces energy consumption.

```python
def quantize_for_power(model, precision='int8'):
    """
    Quantize model for power efficiency
    
    Power savings:
    - FP32 -> FP16: ~50% power reduction
    - FP32 -> INT8: ~75% power reduction
    """
    if precision == 'fp16':
        # Half precision
        return model.half()
    elif precision == 'int8':
        # 8-bit integer quantization
        return quantize_model(model, dtype='int8')
    elif precision == 'int4':
        # 4-bit for extreme power efficiency
        return quantize_model(model, dtype='int4')
```

### 5. Early Exit Networks

Exit inference early when confident.

```python
class EarlyExitNetwork:
    """
    Network with multiple exit points
    """
    def __init__(self, backbone, exit_classifiers, thresholds):
        self.backbone = backbone
        self.exit_classifiers = exit_classifiers
        self.thresholds = thresholds
        
    def forward(self, x, confidence_threshold=0.95):
        """
        Exit early if confidence is high
        """
        for i, (layer, classifier, threshold) in enumerate(
            zip(self.backbone, self.exit_classifiers, self.thresholds)
        ):
            # Process layer
            x = layer(x)
            
            # Check if we can exit
            logits = classifier(x)
            confidence = np.max(softmax(logits))
            
            if confidence > confidence_threshold:
                # Exit early - save power!
                return logits, i
        
        # Final exit
        return logits, len(self.exit_classifiers) - 1

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()
```

### 6. Conditional Computation

Execute only necessary parts of the network.

```python
class ConditionalExecutionNetwork:
    """
    Skip unnecessary computations based on input
    """
    def __init__(self, model, skip_predictor):
        self.model = model
        self.skip_predictor = skip_predictor
        
    def forward(self, x):
        """
        Conditionally execute layers
        """
        for i, layer in enumerate(self.model.layers):
            # Predict if we need this layer
            should_execute = self.skip_predictor.predict(x, layer_id=i)
            
            if should_execute:
                x = layer(x)
            else:
                # Skip layer - save power!
                pass
        
        return x
```

## Workload Management

### 1. Temporal Batching

```python
class TemporalBatcher:
    """
    Batch requests over time for efficiency
    """
    def __init__(self, model, batch_size=8, timeout_ms=100):
        self.model = model
        self.batch_size = batch_size
        self.timeout_ms = timeout_ms
        self.queue = []
        
    def add_request(self, data, callback):
        """
        Add request to batch queue
        """
        self.queue.append((data, callback))
        
        # Process if batch is full
        if len(self.queue) >= self.batch_size:
            self.process_batch()
    
    def process_batch(self):
        """
        Process accumulated requests
        """
        if not self.queue:
            return
        
        # Batch inputs
        batch_data = [item[0] for item in self.queue]
        callbacks = [item[1] for item in self.queue]
        
        # Single inference for batch
        results = self.model.infer(batch_data)
        
        # Return results
        for callback, result in zip(callbacks, results):
            callback(result)
        
        self.queue.clear()
```

### 2. Frame Skipping

```python
def adaptive_frame_skip(video_stream, model, power_budget):
    """
    Skip frames to stay within power budget
    """
    frame_skip = 1
    power_monitor = PowerMonitor()
    
    for frame_idx, frame in enumerate(video_stream):
        # Check if we should process this frame
        if frame_idx % frame_skip != 0:
            # Skip frame - use previous result
            yield previous_result
            continue
        
        # Process frame
        result = model.infer(frame)
        previous_result = result
        
        # Measure power
        current_power = power_monitor.get_power()
        
        # Adjust frame skip based on power consumption
        if current_power > power_budget:
            frame_skip = min(frame_skip + 1, 10)
        elif current_power < power_budget * 0.8:
            frame_skip = max(frame_skip - 1, 1)
        
        yield result
```

### 3. Resolution Scaling

```python
def adaptive_resolution(image, model, power_budget):
    """
    Adjust input resolution based on power budget
    """
    resolutions = [(224, 224), (320, 320), (416, 416), (640, 640)]
    current_res_idx = 0
    
    power_monitor = PowerMonitor()
    
    while True:
        # Get current resolution
        target_size = resolutions[current_res_idx]
        
        # Resize image
        resized = resize_image(image, target_size)
        
        # Infer
        start = time.time()
        result = model.infer(resized)
        elapsed = time.time() - start
        
        # Measure power
        power = power_monitor.get_power()
        energy = power * elapsed
        
        # Adjust resolution
        if energy > power_budget and current_res_idx > 0:
            current_res_idx -= 1
        elif energy < power_budget * 0.8 and current_res_idx < len(resolutions) - 1:
            current_res_idx += 1
        
        yield result, resolutions[current_res_idx]
```

## Hardware-Specific Optimization

### 1. Edge TPUs (Coral)

```python
class CoralPowerOptimization:
    """
    Optimize for Coral Edge TPU
    """
    def __init__(self, model_path):
        from pycoral.adapters import common
        from pycoral.utils import edgetpu
        
        self.interpreter = edgetpu.make_interpreter(model_path)
        self.interpreter.allocate_tensors()
        
    def inference_with_power_awareness(self, image):
        """
        TPU automatically manages power
        Focus on maximizing utilization
        """
        # Preprocess on CPU
        input_data = self.preprocess(image)
        
        # Inference on TPU (power efficient)
        common.set_input(self.interpreter, input_data)
        self.interpreter.invoke()
        output = common.output_tensor(self.interpreter, 0)
        
        # Postprocess on CPU
        result = self.postprocess(output)
        
        return result
```

### 2. Hailo Accelerators

```python
class HailoPowerOptimization:
    """
    Optimize power consumption on Hailo-8
    """
    def __init__(self, hef_path):
        from hailo_platform import Device, HEF, VDevice
        
        self.hef = HEF(hef_path)
        self.device = VDevice()
        
    def set_power_mode(self, mode='balanced'):
        """
        Set power mode
        
        modes:
        - 'performance': Maximum performance
        - 'balanced': Balance power and performance
        - 'power_save': Minimum power consumption
        """
        if mode == 'performance':
            self.device.set_throttling_state(False)
        elif mode == 'power_save':
            self.device.set_throttling_state(True)
    
    def inference_with_power_monitoring(self, input_data):
        """
        Monitor power during inference
        """
        # Enable power measurement
        self.device.set_power_measurement(enable=True)
        
        # Infer
        result = self.infer(input_data)
        
        # Get power stats
        power_info = self.device.get_power_measurement()
        
        return result, power_info
```

### 3. NVIDIA GPUs

```python
class NVIDIAPowerOptimization:
    """
    Optimize power on NVIDIA GPUs
    """
    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        
    def set_power_limit(self, power_limit_watts):
        """
        Set GPU power limit
        """
        power_limit_mw = int(power_limit_watts * 1000)
        pynvml.nvmlDeviceSetPowerManagementLimit(self.handle, power_limit_mw)
    
    def optimize_for_inference(self):
        """
        Configure GPU for power-efficient inference
        """
        # Set persistence mode
        pynvml.nvmlDeviceSetPersistenceMode(self.handle, 1)
        
        # Reduce power limit for inference workload
        max_power = pynvml.nvmlDeviceGetPowerManagementLimit(self.handle)
        inference_power = int(max_power * 0.8)  # 80% of max
        self.set_power_limit(inference_power / 1000.0)
```

## Power Profiling

```python
class PowerProfiler:
    """
    Comprehensive power profiling for ML models
    """
    def __init__(self, model):
        self.model = model
        self.power_monitor = PowerMonitor()
        
    def profile_layers(self, input_data):
        """
        Profile power consumption per layer
        """
        layer_profiles = []
        
        x = input_data
        for i, layer in enumerate(self.model.layers):
            # Measure layer power
            start_time = time.time()
            start_power = self.power_monitor.get_power()
            
            x = layer(x)
            
            end_time = time.time()
            end_power = self.power_monitor.get_power()
            
            energy = (start_power + end_power) / 2 * (end_time - start_time)
            
            layer_profiles.append({
                'layer_id': i,
                'layer_type': type(layer).__name__,
                'energy_j': energy,
                'time_s': end_time - start_time,
                'avg_power_w': (start_power + end_power) / 2
            })
        
        return layer_profiles
    
    def generate_report(self, profiles):
        """
        Generate power efficiency report
        """
        total_energy = sum(p['energy_j'] for p in profiles)
        total_time = sum(p['time_s'] for p in profiles)
        
        print("Power Efficiency Report")
        print("=" * 50)
        print(f"Total Energy: {total_energy:.4f} J")
        print(f"Total Time: {total_time:.4f} s")
        print(f"Average Power: {total_energy/total_time:.4f} W")
        print("\nTop Energy Consumers:")
        
        sorted_profiles = sorted(profiles, key=lambda x: x['energy_j'], reverse=True)
        for profile in sorted_profiles[:5]:
            print(f"  Layer {profile['layer_id']} ({profile['layer_type']}): "
                  f"{profile['energy_j']:.4f} J "
                  f"({profile['energy_j']/total_energy*100:.1f}%)")
```

## Best Practices

1. **Measure First**
   - Profile power consumption
   - Identify hotspots
   - Set power budgets

2. **Model Optimization**
   - Use efficient architectures (MobileNet, EfficientNet)
   - Apply quantization (INT8 or lower)
   - Prune unnecessary weights

3. **Runtime Optimization**
   - Batch requests when possible
   - Use early exit strategies
   - Scale resolution adaptively

4. **Hardware Awareness**
   - Use specialized accelerators
   - Configure power modes appropriately
   - Leverage hardware power management

5. **System-Level Optimization**
   - Reduce memory traffic
   - Minimize data movement
   - Enable hardware accelerators

## Metrics

```python
def calculate_efficiency_metrics(energy_j, inference_time_s, accuracy):
    """
    Calculate power efficiency metrics
    """
    return {
        'energy_per_inference': energy_j,
        'power_watts': energy_j / inference_time_s,
        'fps': 1.0 / inference_time_s,
        'accuracy': accuracy,
        'energy_efficiency': accuracy / energy_j,  # accuracy per joule
        'performance_per_watt': (1.0 / inference_time_s) / (energy_j / inference_time_s)
    }
```

## Summary

Power efficiency is achieved through:

1. **Hardware Selection**: Choose power-efficient accelerators
2. **Model Optimization**: Quantization, pruning, efficient architectures
3. **Dynamic Management**: DVFS, adaptive batching, early exit
4. **Workload Optimization**: Batch processing, frame skipping
5. **Continuous Monitoring**: Profile and adjust based on measurements

## Resources

- [Energy Efficient Deep Learning](https://arxiv.org/abs/2006.00093)
- [NVIDIA Power Management](https://docs.nvidia.com/deploy/nvml-api/)
- [Mobile ML Power Optimization](https://arxiv.org/abs/2011.11621)
- [Edge TPU Performance](https://coral.ai/docs/edgetpu/benchmarks/)

## Related Topics

- [Quantization](quantization.md) - Reduce power through lower precision
- [Memory Hierarchies](memory-hierarchies.md) - Memory access impacts power
- [Tensor Operations](tensor-operations.md) - Efficient computation patterns
