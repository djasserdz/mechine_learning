#!/usr/bin/env python3
"""
TensorFlow GPU Stress Test
Tests GPU at full power with intensive computations
"""

import tensorflow as tf
import time
import numpy as np

print("=" * 70)
print("TensorFlow GPU Stress Test".center(70))
print("=" * 70)

# Check TensorFlow version
print(f"\nTensorFlow Version: {tf.__version__}")

# List available GPUs
gpus = tf.config.list_physical_devices('GPU')
print(f"\nGPUs Available: {len(gpus)}")

if len(gpus) == 0:
    print("\n❌ No GPU detected! Running on CPU.")
    print("Make sure you have:")
    print("  - NVIDIA Driver installed")
    print("  - CUDA Toolkit installed")
    print("  - TensorFlow GPU version installed")
    exit(1)

for gpu in gpus:
    print(f"  ✓ {gpu.name}")
    # Get GPU details
    details = tf.config.experimental.get_device_details(gpu)
    print(f"    Compute Capability: {details.get('compute_capability', 'N/A')}")

# Enable memory growth to use GPU efficiently
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("\n" + "=" * 70)
print("Starting GPU Stress Tests".center(70))
print("=" * 70)

# Test 1: Matrix Multiplication (Most Common ML Operation)
print("\n[Test 1] Large Matrix Multiplication")
print("-" * 70)

matrix_size = 10000
iterations = 100

with tf.device('/GPU:0'):
    a = tf.random.normal([matrix_size, matrix_size])
    b = tf.random.normal([matrix_size, matrix_size])
    
    print(f"Matrix size: {matrix_size}x{matrix_size}")
    print(f"Iterations: {iterations}")
    print("Running... (this will max out your GPU)")
    
    start = time.time()
    for i in range(iterations):
        c = tf.matmul(a, b)
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{iterations}")
    
    end = time.time()
    elapsed = end - start
    
    print(f"\n✓ Completed in {elapsed:.2f} seconds")
    print(f"  Performance: {iterations/elapsed:.2f} iterations/sec")

# Test 2: Convolution Operations (CNN workload)
print("\n[Test 2] Convolutional Neural Network Operations")
print("-" * 70)

batch_size = 128
img_size = 224
channels = 3
num_filters = 512
iterations = 50

with tf.device('/GPU:0'):
    # Create random image batch
    images = tf.random.normal([batch_size, img_size, img_size, channels])
    
    # Create multiple conv layers
    conv1 = tf.keras.layers.Conv2D(num_filters, 3, padding='same', activation='relu')
    conv2 = tf.keras.layers.Conv2D(num_filters, 3, padding='same', activation='relu')
    conv3 = tf.keras.layers.Conv2D(num_filters, 3, padding='same', activation='relu')
    
    print(f"Batch size: {batch_size}")
    print(f"Image size: {img_size}x{img_size}x{channels}")
    print(f"Filters: {num_filters}")
    print(f"Iterations: {iterations}")
    print("Running...")
    
    start = time.time()
    for i in range(iterations):
        x = conv1(images)
        x = conv2(x)
        x = conv3(x)
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{iterations}")
    
    end = time.time()
    elapsed = end - start
    
    print(f"\n✓ Completed in {elapsed:.2f} seconds")
    print(f"  Performance: {iterations/elapsed:.2f} iterations/sec")

# Test 3: Training a Simple Neural Network
print("\n[Test 3] Neural Network Training")
print("-" * 70)

# Create synthetic dataset
num_samples = 10000
num_features = 1000
num_classes = 10
epochs = 20
batch_size = 256

with tf.device('/GPU:0'):
    # Generate random data
    X_train = tf.random.normal([num_samples, num_features])
    y_train = tf.random.uniform([num_samples], maxval=num_classes, dtype=tf.int32)
    y_train = tf.one_hot(y_train, num_classes)
    
    # Build model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(2048, activation='relu', input_shape=(num_features,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(2048, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Training samples: {num_samples}")
    print(f"Features: {num_features}")
    print(f"Model parameters: {model.count_params():,}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print("\nTraining...")
    
    start = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    end = time.time()
    elapsed = end - start
    
    print(f"\n✓ Training completed in {elapsed:.2f} seconds")
    print(f"  Performance: {elapsed/epochs:.2f} seconds/epoch")

# Test 4: Tensor Operations (Mixed workload)
print("\n[Test 4] Mixed Tensor Operations")
print("-" * 70)

size = 5000
iterations = 1000

with tf.device('/GPU:0'):
    print(f"Tensor size: {size}x{size}")
    print(f"Iterations: {iterations}")
    print("Running mixed operations...")
    
    start = time.time()
    for i in range(iterations):
        a = tf.random.normal([size, size])
        b = tf.random.normal([size, size])
        
        # Various operations
        c = tf.matmul(a, b)
        d = tf.nn.relu(c)
        e = tf.nn.softmax(d)
        f = tf.reduce_sum(e)
        
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{iterations}")
    
    end = time.time()
    elapsed = end - start
    
    print(f"\n✓ Completed in {elapsed:.2f} seconds")
    print(f"  Performance: {iterations/elapsed:.2f} operations/sec")

# Test 5: Memory Stress Test
print("\n[Test 5] GPU Memory Stress Test")
print("-" * 70)

with tf.device('/GPU:0'):
    print("Allocating large tensors...")
    tensors = []
    
    try:
        for i in range(10):
            # Allocate 1GB tensors
            tensor_size = int(1024 * 1024 * 256)  # ~1GB per tensor
            t = tf.random.normal([tensor_size])
            tensors.append(t)
            
            # Get memory info
            mem_info = tf.config.experimental.get_memory_info('GPU:0')
            current_mb = mem_info['current'] / (1024**2)
            peak_mb = mem_info['peak'] / (1024**2)
            
            print(f"  Tensor {i+1}: Current memory: {current_mb:.0f}MB, Peak: {peak_mb:.0f}MB")
        
        print("\n✓ Memory stress test completed")
        
    except tf.errors.ResourceExhaustedError:
        print("\n⚠ GPU memory limit reached (this is expected)")
    
    # Clean up
    del tensors

# Summary
print("\n" + "=" * 70)
print("GPU Stress Test Complete!".center(70))
print("=" * 70)

print("\n✓ All tests completed successfully!")
print("\nTo monitor GPU usage in real-time, open another terminal and run:")
print("  watch -n 0.5 nvidia-smi")
print("\nYour GPU is working at full power! 🚀")