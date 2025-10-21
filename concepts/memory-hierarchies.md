# Memory Hierarchies

## Overview

Understanding memory hierarchies is crucial for optimizing deep learning inference on hardware accelerators. Memory access patterns significantly impact performance, often more than raw compute power.

## Memory Hierarchy Levels

```
┌─────────────────────────────────────┐
│         Registers                    │ ← Fastest, Smallest
├─────────────────────────────────────┤
│         L1 Cache                     │
├─────────────────────────────────────┤
│         L2 Cache                     │
├─────────────────────────────────────┤
│         L3 Cache (shared)            │
├─────────────────────────────────────┤
│         Main Memory (RAM)            │
├─────────────────────────────────────┤
│         Device Memory (VRAM/HBM)     │
├─────────────────────────────────────┤
│         Storage (SSD/HDD)            │ ← Slowest, Largest
└─────────────────────────────────────┘
```

### Typical Characteristics

| Level | Size | Latency | Bandwidth | Power |
|-------|------|---------|-----------|-------|
| Registers | 1-32 KB | < 1 cycle | TB/s | Minimal |
| L1 Cache | 32-128 KB | 1-4 cycles | GB/s | Low |
| L2 Cache | 256 KB - 8 MB | 10-20 cycles | GB/s | Low |
| L3 Cache | 8-64 MB | 20-80 cycles | GB/s | Medium |
| RAM | 8-128 GB | 100-300 cycles | GB/s | Medium |
| VRAM/HBM | 4-80 GB | Variable | TB/s | High |
| Storage | TB | ms | GB/s | Low |

## Memory Access Patterns

### 1. Sequential Access

Best performance due to prefetching and cache-line utilization.

```python
# Good: Sequential access
for i in range(n):
    result[i] = data[i] * 2

# Bad: Random access
for i in random_indices:
    result[i] = data[i] * 2
```

### 2. Strided Access

Access elements at regular intervals.

```python
# Small stride (good)
for i in range(0, n, 4):
    process(data[i])

# Large stride (worse)
for i in range(0, n, 1000):
    process(data[i])
```

### 3. Spatial Locality

Accessing nearby memory locations.

```python
# Good spatial locality
for i in range(height):
    for j in range(width):
        image[i][j] = process(image[i][j])

# Poor spatial locality (column-major access of row-major data)
for j in range(width):
    for i in range(height):
        image[i][j] = process(image[i][j])
```

### 4. Temporal Locality

Reusing recently accessed data.

```python
# Good temporal locality - reuse weights
for batch in batches:
    output = weights @ batch  # weights reused

# Poor - loading weights repeatedly
for sample in samples:
    weights = load_weights()  # reload each time
    output = weights @ sample
```

## Cache-Friendly Programming

### 1. Data Layout Optimization

**Row-Major (C-style) vs Column-Major (Fortran-style)**

```python
import numpy as np

# Create arrays with different memory layouts
row_major = np.array([[1, 2, 3], [4, 5, 6]], order='C')
col_major = np.array([[1, 2, 3], [4, 5, 6]], order='F')

# Accessing in memory order is faster
def process_row_major(arr):
    # Iterate in row-major order
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            arr[i, j] *= 2

def process_col_major(arr):
    # Iterate in column-major order
    for j in range(arr.shape[1]):
        for i in range(arr.shape[0]):
            arr[i, j] *= 2
```

### 2. Blocking/Tiling

Break computation into cache-sized chunks.

```python
def matmul_tiled(A, B, tile_size=64):
    """
    Cache-friendly matrix multiplication using tiling
    """
    n, m, k = A.shape[0], A.shape[1], B.shape[1]
    C = np.zeros((n, k))
    
    for i in range(0, n, tile_size):
        for j in range(0, k, tile_size):
            for l in range(0, m, tile_size):
                # Work on tiles that fit in cache
                i_end = min(i + tile_size, n)
                j_end = min(j + tile_size, k)
                l_end = min(l + tile_size, m)
                
                C[i:i_end, j:j_end] += A[i:i_end, l:l_end] @ B[l:l_end, j:j_end]
    
    return C
```

### 3. Loop Fusion

Combine loops to improve data reuse.

```python
# Without fusion - multiple passes over data
for i in range(n):
    temp[i] = x[i] + y[i]

for i in range(n):
    result[i] = temp[i] * z[i]

# With fusion - single pass
for i in range(n):
    temp_val = x[i] + y[i]
    result[i] = temp_val * z[i]
```

### 4. Prefetching

Hint to hardware to load data early.

```python
# Manual prefetching (Python example concept)
def process_with_prefetch(data, batch_size=32):
    for i in range(0, len(data), batch_size):
        # Prefetch next batch while processing current
        batch = data[i:i+batch_size]
        
        # Process current batch
        result = process_batch(batch)
        
        # Prefetch next batch (if available)
        if i + batch_size < len(data):
            next_batch = data[i+batch_size:i+2*batch_size]
            
        yield result
```

## Neural Network Specific Optimizations

### 1. Weight Memory Layout

```python
class OptimizedConv2D:
    def __init__(self, weights):
        # Reorder weights for better cache utilization
        # NCHW -> NHWC or custom layout
        self.weights = self.optimize_layout(weights)
    
    def optimize_layout(self, weights):
        # Rearrange for sequential access during convolution
        # Group weights that are used together
        return rearrange_weights(weights)
```

### 2. Activation Memory Management

```python
class EfficientInference:
    def __init__(self, model):
        self.model = model
        # Pre-allocate buffers for activations
        self.activation_buffers = self.allocate_buffers()
    
    def allocate_buffers(self):
        """
        Allocate fixed memory for intermediate activations
        Reuse memory across layers
        """
        max_size = self.calculate_max_activation_size()
        return np.zeros(max_size, dtype=np.float32)
    
    def forward(self, input_data):
        # Reuse activation buffers instead of allocating new memory
        for layer in self.model.layers:
            output = layer(input_data, buffer=self.activation_buffers)
            input_data = output
        return input_data
```

### 3. Batching for Memory Efficiency

```python
def efficient_batch_processing(model, data, optimal_batch_size):
    """
    Find batch size that maximizes memory utilization
    """
    results = []
    
    for i in range(0, len(data), optimal_batch_size):
        batch = data[i:i+optimal_batch_size]
        
        # Pad last batch to maintain consistent memory access patterns
        if len(batch) < optimal_batch_size:
            batch = pad_to_size(batch, optimal_batch_size)
        
        result = model.infer(batch)
        results.extend(result[:len(batch)])
    
    return results
```

## Hardware-Specific Considerations

### 1. CPU Cache

```python
# L1/L2/L3 cache optimization for CPU inference

def cpu_optimized_inference(weights, activations):
    """
    Optimize for CPU cache hierarchy
    """
    # Ensure data fits in L3 cache when possible
    tile_size = calculate_l3_tile_size()
    
    # Process in tiles
    for tile in create_tiles(weights, tile_size):
        # Tile fits in L3 cache, repeatedly used
        result = process_tile(tile, activations)
```

### 2. GPU Memory

```python
import torch

# GPU memory hierarchy: registers -> shared mem -> L2 -> VRAM

def gpu_optimized_inference(model, data):
    """
    Optimize for GPU memory hierarchy
    """
    # Keep model on GPU (VRAM)
    model = model.cuda()
    
    # Use pinned memory for faster CPU-GPU transfers
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=32,
        pin_memory=True,
        num_workers=4
    )
    
    # Stream data to GPU
    for batch in data_loader:
        # Async copy to GPU
        batch = batch.cuda(non_blocking=True)
        
        with torch.no_grad():
            output = model(batch)
```

### 3. Edge Accelerators (Hailo, Coral)

```python
# On-chip SRAM optimization

def edge_optimized_inference(model, data):
    """
    Optimize for limited on-chip memory
    """
    # Minimize external memory access
    # Use layer fusion
    # Optimize data layout for accelerator
    
    # Ensure intermediate tensors fit in on-chip memory
    compressed_model = compress_for_sram(model)
    
    return compressed_model.infer(data)
```

## Memory Bandwidth Optimization

### 1. Reduce Data Movement

```python
class InPlaceOperations:
    """
    Perform operations in-place to avoid memory copies
    """
    def relu_inplace(self, x):
        # Modify array in-place
        np.maximum(x, 0, out=x)
        return x
    
    def batch_norm_inplace(self, x, gamma, beta):
        # In-place normalization
        x -= x.mean(axis=0, keepdims=True)
        x /= np.sqrt(x.var(axis=0, keepdims=True) + 1e-5)
        x *= gamma
        x += beta
        return x
```

### 2. Memory Pooling

```python
class MemoryPool:
    """
    Reuse memory allocations across inference calls
    """
    def __init__(self, max_size):
        self.pool = {}
        self.max_size = max_size
    
    def get_buffer(self, size):
        # Reuse existing buffer if available
        if size in self.pool:
            return self.pool[size]
        
        # Allocate new buffer
        if len(self.pool) < self.max_size:
            buffer = np.zeros(size)
            self.pool[size] = buffer
            return buffer
        
        # Evict least recently used buffer
        return self.evict_and_allocate(size)
```

### 3. Compression

```python
def quantize_activations(activations):
    """
    Reduce memory bandwidth by using lower precision
    """
    # FP32 -> INT8 reduces bandwidth by 4x
    scale = 127.0 / max(abs(activations.max()), abs(activations.min()))
    quantized = np.round(activations * scale).astype(np.int8)
    return quantized, scale
```

## Profiling Memory Usage

### 1. Python Memory Profiling

```python
import tracemalloc
import time

def profile_memory(func):
    """
    Profile memory usage of a function
    """
    tracemalloc.start()
    
    start_time = time.time()
    result = func()
    end_time = time.time()
    
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    print(f"Current memory: {current / 1024 / 1024:.2f} MB")
    print(f"Peak memory: {peak / 1024 / 1024:.2f} MB")
    print(f"Execution time: {end_time - start_time:.2f} s")
    
    return result
```

### 2. Cache Performance Analysis

```python
import subprocess

def analyze_cache_performance(executable):
    """
    Use perf to analyze cache behavior (Linux)
    """
    cmd = [
        'perf', 'stat',
        '-e', 'cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses',
        executable
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stderr)  # perf outputs to stderr
```

## Best Practices

1. **Understand Your Hardware**
   - Know cache sizes
   - Understand memory bandwidth
   - Profile memory access patterns

2. **Optimize Data Layout**
   - Match access patterns to data layout
   - Use tiling/blocking
   - Minimize stride

3. **Minimize Memory Transfers**
   - Keep data on device
   - Use in-place operations
   - Batch operations

4. **Reuse Data**
   - Exploit temporal locality
   - Use memory pooling
   - Pre-allocate buffers

5. **Measure and Iterate**
   - Profile before optimizing
   - Focus on bottlenecks
   - Validate improvements

## Memory Efficiency Metrics

```python
def calculate_memory_metrics(model, input_size):
    """
    Calculate memory efficiency metrics
    """
    metrics = {
        'model_size': get_model_size(model),
        'activation_memory': calculate_activation_memory(model, input_size),
        'peak_memory': measure_peak_memory(model, input_size),
        'memory_bandwidth_utilization': measure_bandwidth_usage(model)
    }
    
    # Arithmetic intensity: compute / memory access ratio
    flops = calculate_flops(model, input_size)
    bytes_accessed = metrics['activation_memory'] + metrics['model_size']
    metrics['arithmetic_intensity'] = flops / bytes_accessed
    
    return metrics
```

## Summary

Efficient memory usage is critical for performance:

1. **Memory Hierarchy**: Understand the cost of accessing different memory levels
2. **Access Patterns**: Sequential access is faster than random access
3. **Data Layout**: Match layout to access patterns
4. **Caching**: Exploit spatial and temporal locality
5. **Bandwidth**: Minimize data movement between memory levels

## Resources

- [What Every Programmer Should Know About Memory](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf)
- [Memory Hierarchy Design](https://www.coursera.org/lecture/comparch/memory-hierarchy-design-basics-y8bBM)
- [Intel Optimization Manual](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
- [CUDA Memory Optimization](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#memory-optimizations)

## Related Topics

- [Quantization](quantization.md) - Reduce memory usage through lower precision
- [Tensor Operations](tensor-operations.md) - Optimize computation patterns
- [Power Efficiency](power-efficiency.md) - Memory access impacts power consumption
