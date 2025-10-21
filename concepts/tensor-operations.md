# Tensor Operations

## Overview

Tensor operations are the fundamental building blocks of neural networks. Understanding how these operations work at a low level is essential for optimizing inference on hardware accelerators.

## Basic Tensor Operations

### 1. Matrix Multiplication (GEMM)

The most common and computationally intensive operation in neural networks.

```python
import numpy as np

# Basic matrix multiplication: C = A @ B
def matmul(A, B):
    """
    A: (m, k)
    B: (k, n)
    C: (m, n)
    """
    m, k = A.shape
    n = B.shape[1]
    C = np.zeros((m, n))
    
    for i in range(m):
        for j in range(n):
            for l in range(k):
                C[i, j] += A[i, l] * B[l, j]
    
    return C

# NumPy optimized version
C = A @ B  # or np.matmul(A, B)
```

**Computational Complexity**: O(m × n × k)

**Common Uses**:
- Fully connected layers
- Attention mechanisms
- Linear transformations

### 2. Convolution

Core operation for computer vision models.

```python
def conv2d_naive(input, kernel, stride=1, padding=0):
    """
    2D Convolution
    
    input: (batch, in_channels, height, width)
    kernel: (out_channels, in_channels, kernel_h, kernel_w)
    """
    batch, in_c, in_h, in_w = input.shape
    out_c, _, k_h, k_w = kernel.shape
    
    # Add padding
    if padding > 0:
        input = np.pad(input, 
                      ((0,0), (0,0), (padding,padding), (padding,padding)))
        in_h += 2 * padding
        in_w += 2 * padding
    
    # Calculate output dimensions
    out_h = (in_h - k_h) // stride + 1
    out_w = (in_w - k_w) // stride + 1
    
    output = np.zeros((batch, out_c, out_h, out_w))
    
    # Perform convolution
    for b in range(batch):
        for oc in range(out_c):
            for i in range(out_h):
                for j in range(out_w):
                    h_start = i * stride
                    w_start = j * stride
                    
                    # Extract patch
                    patch = input[b, :, 
                                 h_start:h_start+k_h,
                                 w_start:w_start+k_w]
                    
                    # Compute dot product
                    output[b, oc, i, j] = np.sum(patch * kernel[oc])
    
    return output
```

**Computational Complexity**: O(batch × out_c × out_h × out_w × in_c × k_h × k_w)

**Optimizations**:
- Im2Col transformation
- Winograd algorithm
- FFT-based convolution

### 3. Activation Functions

Non-linear transformations applied element-wise.

```python
# ReLU: max(0, x)
def relu(x):
    return np.maximum(0, x)

# Sigmoid: 1 / (1 + e^(-x))
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Tanh: (e^x - e^(-x)) / (e^x + e^(-x))
def tanh(x):
    return np.tanh(x)

# Swish/SiLU: x * sigmoid(x)
def swish(x):
    return x * sigmoid(x)

# GELU: x * Φ(x) where Φ is Gaussian CDF
def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
```

### 4. Pooling Operations

Downsampling operations.

```python
def max_pool2d(input, pool_size=2, stride=2):
    """
    Max pooling operation
    """
    batch, channels, height, width = input.shape
    
    out_h = (height - pool_size) // stride + 1
    out_w = (width - pool_size) // stride + 1
    
    output = np.zeros((batch, channels, out_h, out_w))
    
    for b in range(batch):
        for c in range(channels):
            for i in range(out_h):
                for j in range(out_w):
                    h_start = i * stride
                    w_start = j * stride
                    
                    pool_region = input[b, c,
                                       h_start:h_start+pool_size,
                                       w_start:w_start+pool_size]
                    
                    output[b, c, i, j] = np.max(pool_region)
    
    return output

def avg_pool2d(input, pool_size=2, stride=2):
    """
    Average pooling operation
    """
    # Similar to max_pool2d but uses np.mean()
    pass
```

### 5. Normalization

Stabilize training and improve convergence.

```python
def batch_norm(x, gamma, beta, eps=1e-5):
    """
    Batch normalization
    
    x: (batch, channels, height, width)
    gamma, beta: (channels,)
    """
    mean = x.mean(axis=(0, 2, 3), keepdims=True)
    var = x.var(axis=(0, 2, 3), keepdims=True)
    
    x_norm = (x - mean) / np.sqrt(var + eps)
    output = gamma.reshape(1, -1, 1, 1) * x_norm + beta.reshape(1, -1, 1, 1)
    
    return output

def layer_norm(x, gamma, beta, eps=1e-5):
    """
    Layer normalization
    
    x: (batch, seq_len, features)
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    
    x_norm = (x - mean) / np.sqrt(var + eps)
    output = gamma * x_norm + beta
    
    return output
```

## Optimized Implementations

### 1. Im2Col for Convolution

Transform convolution into matrix multiplication.

```python
def im2col(input, kernel_size, stride, padding):
    """
    Transform image to column matrix for efficient convolution
    """
    batch, in_c, in_h, in_w = input.shape
    k_h, k_w = kernel_size
    
    # Add padding
    if padding > 0:
        input = np.pad(input, 
                      ((0,0), (0,0), (padding,padding), (padding,padding)))
        in_h += 2 * padding
        in_w += 2 * padding
    
    out_h = (in_h - k_h) // stride + 1
    out_w = (in_w - k_w) // stride + 1
    
    # Create column matrix
    col = np.zeros((batch, in_c, k_h, k_w, out_h, out_w))
    
    for i in range(k_h):
        for j in range(k_w):
            col[:, :, i, j, :, :] = input[:, :,
                                          i:i+stride*out_h:stride,
                                          j:j+stride*out_w:stride]
    
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(batch*out_h*out_w, -1)
    return col

def conv2d_im2col(input, kernel, stride=1, padding=0):
    """
    Efficient convolution using im2col
    """
    batch, in_c, in_h, in_w = input.shape
    out_c, _, k_h, k_w = kernel.shape
    
    # Transform input
    col = im2col(input, (k_h, k_w), stride, padding)
    
    # Reshape kernel
    kernel_col = kernel.reshape(out_c, -1).T
    
    # Matrix multiplication
    out = col @ kernel_col
    
    # Reshape output
    out_h = (in_h + 2*padding - k_h) // stride + 1
    out_w = (in_w + 2*padding - k_w) // stride + 1
    out = out.reshape(batch, out_h, out_w, out_c).transpose(0, 3, 1, 2)
    
    return out
```

### 2. Winograd Convolution

Reduce multiplication count for small kernels.

```python
def winograd_conv2d(input, kernel):
    """
    Winograd F(2x2, 3x3) convolution
    Reduces multiplications from 9 to 4 per output
    """
    # Transformation matrices
    G = np.array([
        [1, 0, 0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0, 0, 1]
    ])
    
    B = np.array([
        [1, 0, -1, 0],
        [0, 1, 1, 0],
        [0, -1, 1, 0],
        [0, 1, 0, -1]
    ])
    
    A = np.array([
        [1, 1, 1, 0],
        [0, 1, -1, -1]
    ])
    
    # Transform kernel: U = G @ g @ G.T
    U = G @ kernel @ G.T
    
    # Transform input: V = B.T @ d @ B
    V = B.T @ input @ B
    
    # Element-wise multiplication: M = U * V
    M = U * V
    
    # Transform output: Y = A.T @ M @ A
    output = A.T @ M @ A
    
    return output
```

### 3. Depthwise Separable Convolution

Reduce computation by factoring convolution.

```python
def depthwise_conv2d(input, kernel, stride=1, padding=0):
    """
    Depthwise convolution: each input channel convolved separately
    """
    batch, in_c, in_h, in_w = input.shape
    _, _, k_h, k_w = kernel.shape
    
    # Add padding
    if padding > 0:
        input = np.pad(input,
                      ((0,0), (0,0), (padding,padding), (padding,padding)))
    
    out_h = (in_h + 2*padding - k_h) // stride + 1
    out_w = (in_w + 2*padding - k_w) // stride + 1
    
    output = np.zeros((batch, in_c, out_h, out_w))
    
    for c in range(in_c):
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * stride
                w_start = j * stride
                
                patch = input[:, c:c+1,
                             h_start:h_start+k_h,
                             w_start:w_start+k_w]
                
                output[:, c, i, j] = np.sum(patch * kernel[c], axis=(1,2,3))
    
    return output

def pointwise_conv2d(input, kernel):
    """
    Pointwise (1x1) convolution
    """
    return conv2d_naive(input, kernel, stride=1, padding=0)

def separable_conv2d(input, depthwise_kernel, pointwise_kernel, 
                     stride=1, padding=0):
    """
    Depthwise separable convolution = depthwise + pointwise
    """
    # Depthwise
    x = depthwise_conv2d(input, depthwise_kernel, stride, padding)
    
    # Pointwise
    output = pointwise_conv2d(x, pointwise_kernel)
    
    return output
```

## Hardware Acceleration

### 1. SIMD Operations

Single Instruction Multiple Data for parallel processing.

```python
import numpy as np

# NumPy uses SIMD under the hood
def simd_relu(x):
    """
    Vectorized ReLU - processes multiple elements in parallel
    """
    return np.maximum(0, x)  # SIMD optimized

# vs scalar version
def scalar_relu(x):
    """
    Scalar ReLU - processes one element at a time
    """
    result = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            result[i, j] = max(0, x[i, j])
    return result
```

### 2. Tensor Cores (NVIDIA)

Specialized matrix multiplication units.

```python
import torch

# Use tensor cores for mixed precision
with torch.cuda.amp.autocast():
    # Operations use FP16 + tensor cores
    output = torch.matmul(a, b)  # Accelerated on tensor cores
```

### 3. Fused Operations

Combine operations to reduce memory traffic.

```python
def fused_conv_bn_relu(input, conv_weight, bn_gamma, bn_beta, bn_mean, bn_var):
    """
    Fuse convolution, batch norm, and ReLU
    """
    # Fold batch norm into convolution weights
    std = np.sqrt(bn_var + 1e-5)
    scale = bn_gamma / std
    
    # Adjusted weights and bias
    weight = conv_weight * scale.reshape(-1, 1, 1, 1)
    bias = bn_beta - bn_gamma * bn_mean / std
    
    # Single fused operation
    output = conv2d_naive(input, weight)  # Add bias here
    output = output + bias.reshape(1, -1, 1, 1)
    output = relu(output)
    
    return output
```

## Memory-Efficient Operations

### 1. In-Place Operations

```python
def inplace_relu_(x):
    """
    ReLU that modifies input in-place
    """
    x[x < 0] = 0
    return x

def inplace_add_(x, y):
    """
    In-place addition
    """
    x += y
    return x
```

### 2. Gradient Checkpointing

Trade compute for memory.

```python
class CheckpointedModule:
    """
    Recompute activations during backward pass
    instead of storing them
    """
    def forward(self, x):
        # Don't save activations
        for layer in self.layers:
            x = layer(x)
        return x
    
    def backward(self, grad):
        # Recompute forward pass to get activations
        with torch.no_grad():
            x = self.recompute_forward()
        
        # Compute gradients
        return self.compute_gradients(x, grad)
```

## Performance Optimization

### 1. Operation Fusion

```python
# Before fusion - 3 separate operations
x = conv2d(input, weight1)
x = batch_norm(x, gamma, beta)
x = relu(x)

# After fusion - single operation
x = fused_conv_bn_relu(input, weight1, gamma, beta, mean, var)
```

### 2. Kernel Selection

Choose optimal implementation based on size.

```python
def optimal_matmul(A, B):
    """
    Choose best matmul implementation based on size
    """
    m, k = A.shape
    n = B.shape[1]
    
    if m < 32 or n < 32:
        # Small matrices - use naive implementation
        return matmul_naive(A, B)
    elif k < 512:
        # Medium size - use standard BLAS
        return np.matmul(A, B)
    else:
        # Large matrices - use Strassen or tiled approach
        return matmul_strassen(A, B)
```

### 3. Data Layout Optimization

```python
# NCHW (batch, channels, height, width) - Good for GPU
def nchw_conv(input_nchw, weight):
    return conv2d(input_nchw, weight)

# NHWC (batch, height, width, channels) - Good for CPU/Edge
def nhwc_conv(input_nhwc, weight):
    # Convert to NCHW
    input_nchw = input_nhwc.transpose(0, 3, 1, 2)
    output_nchw = conv2d(input_nchw, weight)
    # Convert back to NHWC
    return output_nchw.transpose(0, 2, 3, 1)
```

## Profiling Operations

```python
import time

def profile_operation(op, *args, num_runs=100):
    """
    Profile execution time of an operation
    """
    # Warmup
    for _ in range(10):
        _ = op(*args)
    
    # Measure
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        result = op(*args)
        end = time.perf_counter()
        times.append(end - start)
    
    return {
        'mean': np.mean(times),
        'std': np.std(times),
        'min': np.min(times),
        'max': np.max(times),
        'p50': np.percentile(times, 50),
        'p95': np.percentile(times, 95)
    }

# Usage
stats = profile_operation(conv2d_naive, input_data, kernel)
print(f"Mean time: {stats['mean']*1000:.2f} ms")
```

## Best Practices

1. **Choose Right Operation**
   - Use depthwise separable for mobile
   - Use standard conv for accuracy-critical tasks

2. **Optimize Data Layout**
   - NCHW for GPUs
   - NHWC for CPUs and edge devices

3. **Enable Fusion**
   - Fuse conv + bn + relu
   - Reduce memory bandwidth

4. **Use Hardware Features**
   - SIMD instructions
   - Tensor cores
   - Specialized accelerators

5. **Profile and Iterate**
   - Measure actual performance
   - Identify bottlenecks
   - Optimize critical paths

## Summary

Efficient tensor operations are key to performance:

1. **GEMM**: Most compute-intensive, optimize first
2. **Convolution**: Use Im2Col, Winograd, or separable variants
3. **Fusion**: Combine operations to reduce memory traffic
4. **Hardware**: Leverage SIMD, tensor cores, and accelerators
5. **Profile**: Measure before and after optimizations

## Resources

- [BLAS (Basic Linear Algebra Subprograms)](http://www.netlib.org/blas/)
- [Intel MKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html)
- [NVIDIA cuBLAS](https://docs.nvidia.com/cuda/cublas/)
- [Fast Algorithms for Convolutional Neural Networks](https://arxiv.org/abs/1509.09308)

## Related Topics

- [Memory Hierarchies](memory-hierarchies.md) - Memory access patterns
- [Quantization](quantization.md) - Reduce precision for faster operations
- [Power Efficiency](power-efficiency.md) - Energy-efficient computation
