#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
from utils import *

# Load and reshape data
x_train, y_train = load_data()
x_train = x_train.reshape(-1, 1)

print('The shape of x_train is:', x_train.shape)
print('The shape of y_train is:', y_train.shape)
print('Number of training examples (m):', len(x_train))

# Plot original data
plt.figure(figsize=(8, 6))
plt.scatter(x_train, y_train, marker='x', c='r', label='data points')
plt.title('Profits vs Population per city')
plt.xlabel('Population in 10,000')
plt.ylabel('Profits in 10,000$')
plt.legend()
plt.show()

def compute_cost(x, w, b, y):
    m = x.shape[0]
    f = w * x + b
    cost = (1/(2*m)) * np.sum((f - y)**2)
    return cost

def compute_gradient(x, w, b, y):
    m = x.shape[0]
    f = x * w + b
    dw = (1/m) * np.sum((f - y) * x)
    db = (1/m) * np.sum((f - y))
    grads = {"dw": dw, "db": db}
    return grads

def gradient_descent(x, y, w, b, alpha=0.01, iteration=1000):
    costs = []
    
    for i in range(iteration):
        grads = compute_gradient(x, w, b, y)
        w = w - alpha * grads["dw"]
        b = b - alpha * grads["db"]
        cost = compute_cost(x, w, b, y)
        costs.append(cost)
        
        # Check for overflow/NaN
        if np.isnan(cost) or np.isinf(cost):
            print(f"Training exploded at iteration {i}! Try smaller learning rate.")
            break
            
        if i % 100 == 0:
            print(f'Cost at {i} iteration: {cost:.4f}')
    
    return w, b, costs

# Initialize parameters
w = 0
b = 0

# Try different learning rates if one doesn't work
learning_rates = [0.001, 0.01, 0.1]

for alpha in learning_rates:
    print(f"\nTrying learning rate: {alpha}")
    try:
        w_final, b_final, costs = gradient_descent(x_train, y_train, w, b, alpha=alpha, iteration=1000)
        print(f'Final w: {w_final:.4f}, b: {b_final:.4f}')
        
        # Plot cost function
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(costs)
        plt.title(f'Cost Function (α = {alpha})')
        plt.xlabel('Iteration')
        plt.ylabel('Cost')
        plt.grid(True)
        
        # Plot regression line
        plt.subplot(1, 2, 2)
        y_prediction = w_final * x_train + b_final
        plt.scatter(x_train, y_train, c='r', marker='x', label='Training data')
        plt.plot(x_train, y_prediction, c='b', label='Regression line')
        plt.title(f'Linear Regression (α = {alpha})')
        plt.xlabel('Population in 10,000')
        plt.ylabel('Profits in 10,000$')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()
        break  # If successful, stop trying other learning rates
        
    except Exception as e:
        print(f"Failed with learning rate {alpha}: {e}")
        continue

# Test with a single prediction
if 'w_final' in locals():
    test_population = 3.5  # 35,000 people
    predicted_profit = w_final * test_population + b_final
    print(f"\nPrediction for population of {test_population*10000}: ${predicted_profit*10000:.2f}")