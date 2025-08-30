# Complete debugging code
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load your data (assuming you have the same dataset)
# data = pd.read_csv('Study.csv')
# x = data[['StudyHours','SleepHours']].values
# y = data['Passed'].values

# For debugging, let's create sample data similar to your plots
np.random.seed(42)
x = np.array([[1, 4], [2, 4], [3, 5], [4, 6], [4, 5], [5, 7], [6, 7], [7, 7], [8, 6], [9, 7], [10, 7],
              [2, 5], [3, 4], [4, 5], [5, 6], [6, 6], [6, 5], [7, 5], [8, 5], [9, 6], [10, 6]])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

print("Data shape:", x.shape, y.shape)
print("Sample data:")
print("X:", x[:5])
print("Y:", y[:5])

# Normalize the data
x_mean = np.mean(x, axis=0)
x_std = np.std(x, axis=0)
norm_x = (x - x_mean) / x_std

print(f"\nNormalization parameters:")
print(f"Mean: {x_mean}")
print(f"Std: {x_std}")

# Create and train model
model = Sequential([
    tf.keras.Input(shape=(2,)),
    Dense(units=1, activation='sigmoid')
])

model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(),
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.1),  # Try higher learning rate
    metrics=['accuracy']
)

# Train with more epochs and verbose output
print("\nTraining model...")
history = model.fit(norm_x, y, epochs=500, verbose=0)

# Get final weights
w, b = model.get_weights()
print(f"\nTrained weights (normalized space):")
print(f"w: {w.flatten()}")
print(f"b: {b[0]}")

# Check model predictions on normalized data
predictions = model.predict(norm_x, verbose=0)
print(f"\nModel predictions (first 10): {predictions.flatten()[:10]}")
print(f"Actual labels (first 10): {y[:10]}")

# Transform back to original space
w_orig = w.flatten() / x_std
b_orig = b[0] - np.dot(w.flatten(), x_mean / x_std)

print(f"\nTransformed weights (original space):")
print(f"w_orig: {w_orig}")
print(f"b_orig: {b_orig}")

# Test the decision boundary equation
test_point = x[0]  # Take first point
decision_value = np.dot(w_orig, test_point) + b_orig
print(f"\nTest decision boundary:")
print(f"Point {test_point}, Decision value: {decision_value}, Should be {'> 0' if y[0] == 1 else '< 0'}")

# Plot everything
plt.figure(figsize=(12, 5))

# Plot 1: Normalized space
plt.subplot(1, 2, 1)
plt.scatter(norm_x[y==0, 0], norm_x[y==0, 1], c='red', marker='x', label="Failed")
plt.scatter(norm_x[y==1, 0], norm_x[y==1, 1], c='blue', marker='o', label="Passed")

# Decision boundary in normalized space
x1_norm = np.linspace(norm_x[:, 0].min(), norm_x[:, 0].max(), 100)
if abs(w.flatten()[1]) > 1e-10:  # Check if weight is not zero
    x2_norm = -(b[0] + w.flatten()[0]*x1_norm) / w.flatten()[1]
    plt.plot(x1_norm, x2_norm, c='green', label="Decision Boundary")
else:
    # Vertical line if w[1] is zero
    x1_boundary = -b[0] / w.flatten()[0]
    plt.axvline(x=x1_boundary, c='green', label="Decision Boundary")

plt.xlabel('Normalized StudyHours')
plt.ylabel('Normalized SleepHours')
plt.title('Normalized Space')
plt.legend()
plt.grid(True)

# Plot 2: Original space
plt.subplot(1, 2, 2)
plt.scatter(x[y==0, 0], x[y==0, 1], c='red', marker='x', label="Failed")
plt.scatter(x[y==1, 0], x[y==1, 1], c='blue', marker='o', label="Passed")

# Decision boundary in original space
x1_vals = np.linspace(x[:, 0].min(), x[:, 0].max(), 100)
if abs(w_orig[1]) > 1e-10:  # Check if weight is not zero
    x2_vals = -(b_orig + w_orig[0]*x1_vals) / w_orig[1]
    plt.plot(x1_vals, x2_vals, c='green', label="Decision Boundary")
else:
    # Vertical line if w_orig[1] is zero
    x1_boundary = -b_orig / w_orig[0]
    plt.axvline(x=x1_boundary, c='green', label="Decision Boundary")

plt.xlabel('StudyHours')
plt.ylabel('SleepHours')
plt.title('Original Space')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# Print training history
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'])
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'])
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.tight_layout()
plt.show()